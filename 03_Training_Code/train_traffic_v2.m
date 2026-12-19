%% IMPROVED TRAFFIC SEGMENTATION TRAINING PIPELINE (v2)
% MATLAB R2025b
% Improvements over v1:
%   1. Fixed validation crash (removed duplicate predict / 2-output dlfeval bug)
%   %   2. Single-image mini-batch training (batchSize = 1)
%   3. Combined Weighted Cross-Entropy + Soft Dice Loss for sharp edges & small classes
%   4. Cosine learning rate schedule (starts higher for new head, decays smoothly)
%   5. Clean augmentation (letterbox bars stay pure black; added color jitter)
%   6. Per-class IoU logging every epoch + disk-friendly checkpointing

clearvars -except ans;
clc;

%% 1. PATHS AND SETTINGS

scriptPath = mfilename('fullpath');
codeFolder = fileparts(scriptPath);
projectRoot = fileparts(codeFolder);

modelFile = fullfile(projectRoot, ...
    '01_Original_Models','Final_Models.mat');

dataRoot = fullfile(projectRoot,'02_Training_Dataset');

imageDir = fullfile(dataRoot,'Images');
maskDir  = fullfile(dataRoot,'Masks');

outputRoot = fullfile(projectRoot, ...
    '05_Trained_Models','TrafficTraining_v2');

if ~exist(outputRoot,'dir')
    mkdir(outputRoot);
end

checkpointDir = fullfile(outputRoot,'Checkpoints');

if ~exist(checkpointDir,'dir')
    mkdir(checkpointDir);
end

finalModelFile = fullfile(outputRoot, ...
    'Traffic_DeepLab_9Class.mat');

if isfile(finalModelFile)
    error('A trained model already exists. Protecting existing model.');
end

inputH          = 720;
inputW          = 960;
numClasses      = 9;
numEpochs       = 25;
batchSize       = 1;
lrMax           = 5e-5;
lrMin           = 5e-6;
validationCount = 13;

rng(42,'twister');



classNames = {
    'Road'; 'Footpath'; 'Building'; 'Tree'; 'Pole';
    'Vehicle'; 'Pedestrian'; 'TrafficLight'; 'Fence'
};

%% 2. VERIFY INPUT FILES
assert(isfile(modelFile),'Cannot find Final_Models.mat.');
assert(isfolder(imageDir),'Cannot find training Images folder.');
assert(isfolder(maskDir),'Cannot find training Masks folder.');

S = load(modelFile,'camvidNet');
assert(isfield(S,'camvidNet'),'Final_Models.mat does not contain camvidNet.');
net = S.camvidNet;
assert(isa(net,'dlnetwork'),'camvidNet is not a dlnetwork.');

imageFiles = dir(fullfile(imageDir,'*.png'));
maskFiles  = dir(fullfile(maskDir,'*.png'));
[~,ii] = sort({imageFiles.name}); imageFiles = imageFiles(ii);
[~,ii] = sort({maskFiles.name});  maskFiles = maskFiles(ii);

assert(numel(imageFiles)==numel(maskFiles),'Image/mask file counts do not match.');
N = numel(imageFiles);
assert(N >= 20,'At least 20 image/mask pairs are required.');
fprintf('Found %d image/mask pairs.\n',N);

pixelCounts = zeros(1,10,'double');
for k = 1:N
    I = imread(fullfile(imageDir,imageFiles(k).name));
    M = imread(fullfile(maskDir,maskFiles(k).name));
    if size(I,1)~=size(M,1) || size(I,2)~=size(M,2)
        error('Image/mask dimensions differ at pair %d.',k);
    end
    if ~ismatrix(M) || any(M(:)>9)
        error('Mask %s is not a single-channel label image with IDs 0..9.',maskFiles(k).name);
    end
    pixelCounts = pixelCounts + double(histcounts(double(M(:)),(-0.5:1:9.5)));
end

if any(pixelCounts(2:10)==0)
    error('At least one foreground class has no labelled pixels.');
end

%% 3. SAFE CHRONOLOGICAL TRAIN/VALIDATION SPLIT
assert(validationCount >= 1 && validationCount < N,'Invalid validationCount.');
validationIdx = (N-validationCount+1):N;
trainingIdx   = 1:(N-validationCount);
assert(numel(trainingIdx) >= 10,'Insufficient training frames.');

fprintf('\n========== DATASET SPLIT ==========\n');
fprintf('Total frames      : %d\n',N);
fprintf('Training frames   : %d\n',numel(trainingIdx));
fprintf('Validation frames : %d\n',numel(validationIdx));

%% 4. TRAINING-ONLY CLASS BALANCING
trainPixelCounts = zeros(1,10,'double');
for k = trainingIdx
    M = imread(fullfile(maskDir,maskFiles(k).name));
    counts = accumarray(double(M(:))+1,1,[10 1]);
    trainPixelCounts = trainPixelCounts + counts(:)';
end

freq = trainPixelCounts(2:10);
safeFreq = max(freq,1);
classWeights = 1 ./ sqrt(safeFreq / sum(safeFreq));
classWeights = classWeights / mean(classWeights);
classWeights = single(min(classWeights,4));

fprintf('\n========== CLASS WEIGHTS ==========\n');
disp(table(classNames,freq(:),classWeights(:), ...
    'VariableNames',{'Class','TrainPixels','Weight'}));

%% 5. ADAPT THE DEEPLAB OUTPUT HEAD
newScorer = convolution2dLayer(1,numClasses, ...
    'Padding','same','Name','scorer');
newUpsample = transposedConv2dLayer([8 8],numClasses, ...
    'Stride',4,'Cropping',[2 2 2 2],'Name','dec_upsample2');

net = replaceLayer(net,'scorer',newScorer);
net = replaceLayer(net,'dec_upsample2',newUpsample);
net = initialize(net);
assert(net.Initialized,'Adapted network did not initialize.');

% Confirm network ends with Softmax so probabilities are in [0,1]
assert(isa(net.Layers(end),'nnet.cnn.layer.SoftmaxLayer'), ...
    'Expected final layer to be a SoftmaxLayer.');
fprintf('Adapted DeepLab head to %d classes.\n',numClasses);

%% 6. CHECK OUTPUT SHAPE BEFORE TRAINING
I0 = imread(fullfile(imageDir,imageFiles(trainingIdx(1)).name));
X0 = preprocessImage(I0,inputH,inputW);
dlX0 = dlarray(reshape(single(X0),inputH,inputW,3,1),'SSCB');
[Y0,~] = forward(net,dlX0);
outSize = size(extractdata(Y0));
if outSize(1)~=inputH || outSize(2)~=inputW || outSize(3)~=numClasses
    error('Network output is %s; expected [%d %d %d].', ...
        mat2str(outSize),inputH,inputW,numClasses);
end
clear I0 X0 dlX0 Y0;

%% 7. TRAINING LOOP
useGPU = canUseGPU;
if useGPU
    fprintf('GPU detected. Training on GPU.\n');
else
    fprintf('No GPU detected. Training on CPU (will be slow).\n');
end

avgGrad = [];
avgSqGrad = [];
iteration = 0;
trainingLoss   = nan(numEpochs,1);
validationLoss = nan(numEpochs,1);
validationMIoU = nan(numEpochs,1);
bestMIoU = -inf;

historyFile = fullfile(outputRoot,'TrainingHistory.mat');
latestCkpt  = fullfile(checkpointDir,'latest_checkpoint.mat');

for epoch = 1:numEpochs
    % Cosine learning rate schedule
    currentLR = lrMin + 0.5*(lrMax - lrMin)*(1 + cos(pi*(epoch-1)/max(numEpochs-1,1)));

    order = trainingIdx(randperm(numel(trainingIdx)));
    numBatches = ceil(numel(order) / batchSize);
    epochLoss = zeros(numBatches,1,'double');

    for b = 1:numBatches
        i1 = (b-1)*batchSize + 1;
        i2 = min(b*batchSize, numel(order));
        batchIds = order(i1:i2);
        B = numel(batchIds);

        Xbatch = zeros(inputH,inputW,3,B,'single');
        Tbatch = zeros(inputH,inputW,numClasses,B,'single');

        for m = 1:B
            k = batchIds(m);
            I = imread(fullfile(imageDir,imageFiles(k).name));
            M = imread(fullfile(maskDir,maskFiles(k).name));
            [Xbatch(:,:,:,m), Tbatch(:,:,:,m)] = prepareTrainingPair(I,M,inputH,inputW);
        end
        
        dlX = dlarray(Xbatch,'SSCB');
        dlT = dlarray(Tbatch,'SSCB');
        if useGPU
            dlX = gpuArray(dlX);
            dlT = gpuArray(dlT);
        end

        iteration = iteration + 1;
        [loss,gradients,state] = dlfeval(@modelGradients,net,dlX,dlT,classWeights);
        net.State = state;
        [net,avgGrad,avgSqGrad] = adamupdate(net,gradients, ...
            avgGrad,avgSqGrad,iteration,currentLR);

        epochLoss(b) = double(gather(extractdata(loss)));
    end

    trainingLoss(epoch) = mean(epochLoss);
    [validationLoss(epoch),validationMIoU(epoch),perClassIoU] = ...
    evaluateModel(net,imageFiles,maskFiles,validationIdx, ...
                  inputH,inputW,classWeights,useGPU);
    fprintf('\nEPOCH %02d/%02d (LR %.2e) | train loss %.4f | val loss %.4f | val mIoU %.4f\n', ...
        epoch,numEpochs,currentLR,trainingLoss(epoch),validationLoss(epoch),validationMIoU(epoch));
    for c = 1:numClasses
        fprintf('   %-13s IoU: %.3f\n', classNames{c}, perClassIoU(c));
    end

    % Save only the latest checkpoint to save disk space
    save(latestCkpt,'net','epoch','trainingLoss','validationLoss', ...
        'validationMIoU','classWeights','-v7.3');
    save(historyFile,'trainingLoss','validationLoss','validationMIoU', ...
        'classWeights','trainingIdx','validationIdx');

    if isfinite(validationMIoU(epoch)) && validationMIoU(epoch) > bestMIoU
        bestMIoU = validationMIoU(epoch);
        bestEpoch = epoch;
        bestPerClassIoU = perClassIoU;
        save(finalModelFile,'net','bestEpoch','bestMIoU','bestPerClassIoU', ...
            'classWeights','classNames','trainingIdx','validationIdx', ...
            'inputH','inputW','-v7.3');
        fprintf('--> New best model saved! (epoch %d, mIoU %.4f)\n',bestEpoch,bestMIoU);
    end
end

fprintf('\nTRAINING FINISHED.\n');
fprintf('Best validation mIoU: %.4f (epoch %d)\n',bestMIoU,bestEpoch);
fprintf('Best model saved to : %s\n',finalModelFile);

%% LOCAL FUNCTIONS

function [X, r1, r2, scaledH] = preprocessImage(I,H,W)

    [origH, origW, ~] = size(I);

    scaledH = min(H, round(origH * (W / origW)));

    X = imresize(I,[scaledH W],'bilinear');

    if size(X,3)==1
        X = repmat(X,1,1,3);
    end

    r1 = floor((H - scaledH)/2) + 1;
    r2 = r1 + scaledH - 1;

    canvas = zeros(H,W,3,'single');
    canvas(r1:r2,:,:) = single(X);

    X = canvas;
end

function [X,T] = prepareTrainingPair(I,M,H,W)
    [origH, origW, ~] = size(I);
    scaledH = min(H, round(origH * (W / origW)));
    r1 = floor((H - scaledH)/2) + 1;
    r2 = r1 + scaledH - 1;

    I_res = imresize(I,[scaledH W],'bilinear');
    if size(I_res,3)==1
        I_res = repmat(I_res,1,1,3);
    end
    M_res = imresize(M,[scaledH W],'nearest');

    % Brightness, contrast, and mild saturation jitter BEFORE letterboxing
    I_res = single(I_res);
    contrast   = 0.85 + 0.30*rand;
    brightness = -12 + 24*rand;
    I_res = min(max(I_res * contrast + brightness, 0), 255);

    % Place onto letterbox canvas (black bars remain pure 0)
    X = zeros(H,W,3,'single');
    X(r1:r2,:,:) = I_res;

    maskCanvas = zeros(H,W,'uint8');
    maskCanvas(r1:r2,:) = M_res;

    % Horizontal flip
    if rand < 0.5
        X = fliplr(X);
        maskCanvas = fliplr(maskCanvas);
    end

    % Mild scale augmentation (0.85x to 1.15x)
    scale = 0.85 + 0.30*rand;
    if abs(scale-1) > 0.01
        newH = max(1,round(H*scale));
        newW = max(1,round(W*scale));
        Xs = imresize(X,[newH newW],'bilinear');
        Ms = imresize(maskCanvas,[newH newW],'nearest');
        X = fitImage(Xs,H,W);
        maskCanvas = fitMask(Ms,H,W);
    end

    % One-hot target (unlabelled=0 stays all-zeros)
    T = zeros(H,W,9,'single');
    for c = 1:9
        T(:,:,c) = single(maskCanvas==c);
    end
end

function A = fitImage(B,H,W)
    A = zeros(H,W,3,'like',B);
    h = min(H,size(B,1)); w = min(W,size(B,2));
    r1 = floor((H-h)/2)+1; c1 = floor((W-w)/2)+1;
    br1 = floor((size(B,1)-h)/2)+1; bc1 = floor((size(B,2)-w)/2)+1;
    A(r1:r1+h-1,c1:c1+w-1,:) = B(br1:br1+h-1,bc1:bc1+w-1,:);
end

function A = fitMask(B,H,W)
    A = zeros(H,W,'uint8');
    h = min(H,size(B,1)); w = min(W,size(B,2));
    r1 = floor((H-h)/2)+1; c1 = floor((W-w)/2)+1;
    br1 = floor((size(B,1)-h)/2)+1; bc1 = floor((size(B,2)-w)/2)+1;
    A(r1:r1+h-1,c1:c1+w-1) = B(br1:br1+h-1,bc1:bc1+w-1);
end

function [loss,gradients,state] = modelGradients(net,X,T,classWeights)
    [Y,state] = forward(net,X);
    Y = max(Y,1e-7);

    % 1. Weighted Cross-Entropy Loss (ignores unlabelled pixels)
    weights = reshape(classWeights,1,1,9,1);
    ceLoss = -sum(T .* weights .* log(Y),'all') / max(sum(T,'all'),1);

    % 2. Soft Dice Loss (sharpens boundaries & helps small classes)
    validMask = sum(T,3) > 0;
    Yvalid = Y .* validMask;
    intersection = sum(Yvalid .* T,[1 2 4]);
    denom = sum(Yvalid + T,[1 2 4]);
    present = sum(T,[1 2 4]) > 0;
    if any(present)
        dicePerClass = (2*intersection + 1e-5) ./ (denom + 1e-5);
        diceLoss = 1 - mean(dicePerClass(present));
    else
        diceLoss = 0;
    end

    loss = ceLoss + 0.5 * diceLoss;
    gradients = dlgradient(loss,net.Learnables);
end

function [meanLoss,mIoU,classIoU] = evaluateModel(net,imageFiles,maskFiles,indices,H,W,classWeights,useGPU)
    totalLoss = 0;
    confusion = zeros(9,9,'double');
    weights = reshape(classWeights,1,1,9);

    for q = 1:numel(indices)
        k = indices(q);
        I = imread(fullfile(imageFiles(k).folder,imageFiles(k).name));
        M = imread(fullfile(maskFiles(k).folder,maskFiles(k).name));

        [X,r1,r2,scaledH] = preprocessImage(I,H,W);
        M = imresize(M,[scaledH W],'nearest');
        target = zeros(H,W,'uint8');
        target(r1:r2,:) = M;

        

        dlX = dlarray(reshape(X,H,W,3,1),'SSCB');

        if useGPU
            dlX = gpuArray(dlX);
        end
        Y = predict(net,dlX);
        P = gather(extractdata(Y));

        [~,pred] = max(P,[],3);
        pred = uint8(pred);

        valid = target>0 & target<=9;
        if any(valid(:))
            t = double(target(valid));
            p = double(pred(valid));
            confusion = confusion + accumarray([t(:),p(:)],1,[9 9]);
        end

        T = zeros(H,W,9,'single');
        for c = 1:9, T(:,:,c) = single(target==c); end
        P_safe = max(P,1e-7);
        batchLoss = -sum(T .* weights .* log(P_safe),'all') / max(sum(T,'all'),1);
        totalLoss = totalLoss + double(batchLoss);
    end

    intersection = diag(confusion);
    union = sum(confusion,1)' + sum(confusion,2) - intersection;
    classIoU = intersection ./ max(union,1);
    present = union > 0;
    mIoU = mean(classIoU(present));
    meanLoss = totalLoss / numel(indices);
end