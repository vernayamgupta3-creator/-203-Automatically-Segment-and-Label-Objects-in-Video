clc;
clear;

%% PROJECT PATHS
scriptPath = mfilename('fullpath');
codeFolder = fileparts(scriptPath);
projectRoot = fileparts(codeFolder);

modelFile = fullfile(projectRoot, ...
    '01_Original_Models','Final_Models.mat');

definitionsFile = fullfile(projectRoot, ...
    '01_Original_Models','labelDefinitions.mat');

assert(isfile(modelFile),'Trained models file not found.');
assert(isfile(definitionsFile),'Label definitions file not found.');

%% LOAD THREE TRAINED MODELS
load(modelFile,'yoloxDetector','sam','camvidNet');

%% SELECT TEST VIDEO
[fileName,filePath] = uigetfile( ...
    {'*.mp4;*.avi;*.mov','Video Files'}, ...
    'Select a test video');

if isequal(fileName,0)
    error('No test video selected.');
end

videoFile = fullfile(filePath,fileName);
videoReader = VideoReader(videoFile);

if videoReader.Duration < 1
    error('Test video duration is invalid.');
end

fprintf('Test video: %s\n',videoFile);
fprintf('Duration: %.2f seconds\n',videoReader.Duration);
fprintf('FPS: %.2f\n',videoReader.FrameRate);

samplingInterval = 1;
sampleTimes = 0:samplingInterval:(ceil(videoReader.Duration)-1);

%% CREATE OUTPUT FOLDERS
[~,videoName,~] = fileparts(videoFile);

resultsRoot = fullfile(projectRoot,'07_Test_Results');
outputFolder = fullfile(resultsRoot,[videoName '_Results']);

if exist(outputFolder,'dir')
    error('Results folder already exists. Choose another video or rename the existing folder.');
end

labelFolder = fullfile(outputFolder,'PixelLabels');

mkdir(outputFolder);
mkdir(labelFolder);

fprintf('Output folder:\n%s\n',outputFolder);

%% DEFINE PIXEL-LABEL CLASSES
pixelLabelNames = ["Road";"Footpath";"Building";"Tree";"Pole"; ...
                   "Vehicle";"Pedestrian";"TrafficLight";"Fence"];

colorMap = [
    0   0   0;       % Background
    0   1   0;       % Road
    1   1   0;       % Footpath
    0.5 0   0.8;     % Building
    0.5 0   0.8;     % Tree
    1   0   0;       % Pole
    1   0   0;       % Vehicle
    0   0   1;       % Pedestrian
    1   0.5 0;       % TrafficLight
    0.5 0   0.8      % Fence
];

%% LOAD LABEL DEFINITIONS
L = load(definitionsFile,'S');

L.S.Group = cellstr(L.S.Group);

ldc = labelDefinitionCreator(L.S);
labelDefinitions = create(ldc);

%% Create matching processed video
safeVideoName = regexprep(videoName,'[^A-Za-z0-9_]','_');

processedVideoFile = fullfile(outputFolder, ...
    ['video_' safeVideoName '_ProcessedVideo.mp4']);

videoWriter = VideoWriter(processedVideoFile,'MPEG-4');
videoWriter.FrameRate = 1;
open(videoWriter);

maskedVideoFile = fullfile(outputFolder, ...
    [videoName '_MaskedVideo.mp4']);

maskedVideoWriter = VideoWriter(maskedVideoFile,'MPEG-4');
maskedVideoWriter.FrameRate = 1;
open(maskedVideoWriter);

%% Process the complete video
frameCount = 0;
totalDetections = 0;

for sampleTime = sampleTimes

    videoReader.CurrentTime = sampleTime;

    if ~hasFrame(videoReader)
        break;
    end

    I = readFrame(videoReader);
    frameCount = frameCount + 1;
    writeVideo(videoWriter,I);

    [originalHeight,originalWidth,~] = size(I);

    %% A. DeepLab semantic segmentation
    Iresize = imresize(I,[540 960]);

    paddedImage = zeros(720,960,3,'like',Iresize);
    paddedImage(91:630,:,:) = Iresize;

    semanticLabels = semanticseg(paddedImage,camvidNet);

    semanticCrop = semanticLabels(91:630,:);

    semanticOriginal = imresize( ...
        semanticCrop,[originalHeight originalWidth],'nearest');

    %% B. Create initial pixel mask
    pixelMask = zeros(originalHeight,originalWidth,'uint8');

    pixelMask(semanticOriginal == 'C4') = 1; % Road
    pixelMask(semanticOriginal == 'C5') = 2; % Footpath
    pixelMask(semanticOriginal == 'C2') = 3; % Building
    pixelMask(semanticOriginal == 'C6') = 4; % Tree
    pixelMask(semanticOriginal == 'C3') = 5; % Pole
    pixelMask(semanticOriginal == 'C8') = 9; % Fence

    %% C. YOLOX object detection
    [boxes,scores,labels] = detect(yoloxDetector,I);

    totalDetections = totalDetections + size(boxes,1);

    %% D. SAM object segmentation
    if ~isempty(boxes)

        embeddings = extractEmbeddings(sam,I);

        for k = 1:size(boxes,1)

            objectLabel = lower(string(labels(k)));

            if objectLabel == "car" || objectLabel == "truck" || ...
                    objectLabel == "motorcycle"

                pixelClassID = 6;

            elseif objectLabel == "person"

                pixelClassID = 7;

            elseif objectLabel == "traffic light"

                pixelClassID = 8;

            else
                continue;
            end

            objectMask = segmentObjectsFromEmbeddings( ...
                sam,embeddings,size(I),BoundingBox=boxes(k,:));

            if iscell(objectMask)
                if isempty(objectMask)
                    continue;
                end
                objectMask = objectMask{1};
            end

            if isempty(objectMask)
                continue;
            end

            objectMask = logical(objectMask);
            fprintf('SAM mask size: %s\n',mat2str(size(objectMask)));

            if ~isequal(size(objectMask),[originalHeight originalWidth])
                objectMask = imresize(objectMask, ...
                    [originalHeight originalWidth],'nearest');
            end

            pixelMask(objectMask) = uint8(pixelClassID);

        end
    end

    %% E. Save pixel-label mask
    labelFile = fullfile(labelFolder, ...
        sprintf('frame_%06d.png',frameCount));

    imwrite(pixelMask,labelFile);

    %% F. Create coloured segmentation overlay
    labelRGB = ind2rgb(double(pixelMask)+1,colorMap);

    maskedFrame = I;
    maskPresent = pixelMask > 0;

    for channel = 1:3
        channelData = maskedFrame(:,:,channel);
        overlayChannel = uint8(255*labelRGB(:,:,channel));

        channelData(maskPresent) = uint8( ...
            0.5*double(channelData(maskPresent)) + ...
            0.5*double(overlayChannel(maskPresent)));

        maskedFrame(:,:,channel) = channelData;
    end

    writeVideo(maskedVideoWriter,maskedFrame);

    if mod(frameCount,10) == 0
        fprintf('Processed frames: %d\n',frameCount);
    end

end

close(videoWriter);
close(maskedVideoWriter);

%% Connect the processed video to Ground Truth
videoSource = groundTruthDataSource(processedVideoFile);

sourceTimeStamps = videoSource.TimeStamps;

fprintf('Total video timestamps: %d\n',numel(sourceTimeStamps));

fprintf('\nTotal frames processed: %d\n',frameCount);

%% Collect pixel-label files
fileInfo = dir(fullfile(labelFolder,'frame_*.png'));

[~,sortOrder] = sort({fileInfo.name});
fileInfo = fileInfo(sortOrder);

labelFiles = fullfile(labelFolder,{fileInfo.name})';

fprintf('Total pixel masks saved: %d\n',numel(labelFiles));

%% Create Ground Truth dataset
if numel(sourceTimeStamps) ~= numel(labelFiles)
    error('Video timestamps and pixel masks do not match.');
end
fprintf('Frame count: %d | Timestamp count: %d | Mask count: %d\n', ...
    frameCount,numel(sourceTimeStamps),numel(labelFiles));

assert(numel(labelFiles) == numel(sourceTimeStamps), ...
    'Mismatch between mask files and video timestamps.');

labelData = timetable( ...
    sourceTimeStamps(:), ...
    labelFiles(:), ...
    'VariableNames', {'PixelLabelData'});

gTruth = groundTruth( ...
    videoSource, ...
    labelDefinitions, ...
    labelData);

fprintf('Ground Truth dataset created successfully!\n');

%% Save final results
save(fullfile(outputFolder,'Final_GroundTruth.mat'), ...
    'gTruth','-v7.3');

save(fullfile(outputFolder,'Final_Pipeline_Settings.mat'), ...
    'videoFile','frameCount','totalDetections', ...
    'pixelLabelNames','colorMap','-v7.3');

fprintf('\n================================\n');
fprintf('PIPELINE COMPLETED SUCCESSFULLY\n');
fprintf('Frames processed: %d\n',frameCount);
fprintf('Masks saved: %d\n',numel(labelFiles));
fprintf('Output folder: %s\n',outputFolder);
fprintf('================================\n');

%% Open Video Labeler
videoLabeler(gTruth);