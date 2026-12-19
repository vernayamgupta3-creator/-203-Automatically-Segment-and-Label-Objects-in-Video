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
    0   0.7 0.7;     % Tree
    1   0   0;       % Pole
    1   0   1;       % Vehicle
    0   0   1;       % Pedestrian
    1   0.5 0;       % TrafficLight
    0.6 0.3 0;       % Fence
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
videoWriter.FrameRate = videoReader.FrameRate;
open(videoWriter);

maskedVideoFile = fullfile(outputFolder, ...
    [videoName '_MaskedVideo.mp4']);

maskedVideoWriter = VideoWriter(maskedVideoFile,'MPEG-4');
maskedVideoWriter.FrameRate = videoReader.FrameRate;
open(maskedVideoWriter);

%% Process the complete video
frameCount = 0;
totalDetections = 0;

%% INITIALIZE VEHICLE TRACKING
tracks = struct( ...
    'id', {}, ...
    'kalmanFilter', {}, ...
    'bbox', {}, ...
    'age', {}, ...
    'totalVisibleCount', {}, ...
    'consecutiveInvisibleCount', {});

nextTrackID = 1;
maxInvisibleFrames = 60;
assignmentThreshold = 0.65;
historyFrame = zeros(0,1);
historyID = zeros(0,1);
historyBox = zeros(0,4);

while hasFrame(videoReader)

    I = readFrame(videoReader);
    frameCount = frameCount + 1;
   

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
    %% FILTER VEHICLE DETECTIONS FOR TRACKING
vehicleMask = ismember(lower(string(labels)), ...
    ["car","truck","motorcycle"]);

vehicleBoxes = boxes(vehicleMask,:);
vehicleScores = scores(vehicleMask);

if ~isempty(vehicleBoxes)
    [vehicleBoxes,vehicleScores] = ...
        selectStrongestBbox(vehicleBoxes,vehicleScores);
end
%% TRACKING: DETECTION CENTRES

numberOfDetections = size(vehicleBoxes,1);
detectionCentres = zeros(numberOfDetections,2);

for d = 1:numberOfDetections
    b = vehicleBoxes(d,:);
    detectionCentres(d,:) = ...
        [b(1)+b(3)/2, b(2)+b(4)/2];
end

%% TRACKING: PREDICT EXISTING TRACK POSITIONS

numberOfTracks = numel(tracks);
predictedBoxes = zeros(numberOfTracks,4);
predictedCentres = zeros(numberOfTracks,2);

for t = 1:numberOfTracks
    predictedState = predict(tracks(t).kalmanFilter);
    predictedCentres(t,:) = predictedState(1:2)';

    oldBox = tracks(t).bbox;

    dx = predictedState(1)-(oldBox(1)+oldBox(3)/2);
    dy = predictedState(2)-(oldBox(2)+oldBox(4)/2);

    predictedBoxes(t,:) = ...
        [oldBox(1)+dx,oldBox(2)+dy,oldBox(3),oldBox(4)];
end
%% TRACKING: HUNGARIAN ASSIGNMENT

if numberOfTracks > 0 && numberOfDetections > 0

    costMatrix = zeros(numberOfTracks,numberOfDetections);

    for t = 1:numberOfTracks
        for d = 1:numberOfDetections

            distance = norm( ...
                predictedCentres(t,:) - detectionCentres(d,:));

            scale = max(50,hypot( ...
                predictedBoxes(t,3),predictedBoxes(t,4)));

            normalisedDistance = distance/scale;

            overlap = bboxIoU( ...
                predictedBoxes(t,:),vehicleBoxes(d,:));

            cost = 0.6*(1-overlap) + ...
                   0.4*min(normalisedDistance,1);

            if normalisedDistance > 2.5 || ...
                    (overlap < 0.01 && normalisedDistance > 1.0)
                cost = 1e5;
            end

            costMatrix(t,d) = cost;
        end
    end

    [assignments,unassignedTracks,unassignedDetections] = ...
        assignDetectionsToTracks( ...
            costMatrix,assignmentThreshold);

else

    assignments = zeros(0,2);
    unassignedTracks = (1:numberOfTracks)';
    unassignedDetections = (1:numberOfDetections)';

end

%% TRACKING: UPDATE MATCHED TRACKS

for k = 1:size(assignments,1)

    trackIndex = assignments(k,1);
    detectionIndex = assignments(k,2);

    correct(tracks(trackIndex).kalmanFilter, ...
        detectionCentres(detectionIndex,:));

    tracks(trackIndex).bbox = vehicleBoxes(detectionIndex,:);
    tracks(trackIndex).age = tracks(trackIndex).age + 1;
    tracks(trackIndex).totalVisibleCount = ...
        tracks(trackIndex).totalVisibleCount + 1;
    tracks(trackIndex).consecutiveInvisibleCount = 0;

end

%% TRACKING: UPDATE UNMATCHED TRACKS

for k = 1:numel(unassignedTracks)

    trackIndex = unassignedTracks(k);

    tracks(trackIndex).bbox = predictedBoxes(trackIndex,:);
    tracks(trackIndex).age = tracks(trackIndex).age + 1;
    tracks(trackIndex).consecutiveInvisibleCount = ...
        tracks(trackIndex).consecutiveInvisibleCount + 1;

end

%% TRACKING: CREATE NEW TRACKS

for k = 1:numel(unassignedDetections)

    detectionIndex = unassignedDetections(k);
    centroid = detectionCentres(detectionIndex,:);

    kf = configureKalmanFilter( ...
        'ConstantVelocity',centroid,[200 50],[100 25],25);

    newTrack.id = nextTrackID;
    newTrack.kalmanFilter = kf;
    newTrack.bbox = vehicleBoxes(detectionIndex,:);
    newTrack.age = 1;
    newTrack.totalVisibleCount = 1;
    newTrack.consecutiveInvisibleCount = 0;

    tracks(end+1) = newTrack;
    nextTrackID = nextTrackID + 1;

end

%% TRACKING: REMOVE OLD TRACKS

if ~isempty(tracks)
    invisibleCounts = [tracks.consecutiveInvisibleCount];
    tracks(invisibleCounts > maxInvisibleFrames) = [];
end
%% TRACKING: RECORD FRAME RESULTS

for t = 1:numel(tracks)

    if tracks(t).consecutiveInvisibleCount == 0

        historyFrame(end+1,1) = frameCount;
        historyID(end+1,1) = tracks(t).id;
        historyBox(end+1,:) = tracks(t).bbox;

    end

end

    %% G. Draw vehicle tracking annotations

    annotatedFrame = I;

    for t = 1:numel(tracks)

        if tracks(t).consecutiveInvisibleCount == 0

            bbox = tracks(t).bbox;
            vehicleID = tracks(t).id;

            annotatedFrame = insertShape(annotatedFrame, ...
                'Rectangle',bbox, ...
                'Color',[1 0.65 0], ...
                'LineWidth',3);

            label = sprintf('CAR %02d',vehicleID);

            annotatedFrame = insertText(annotatedFrame, ...
                [bbox(1),max(1,bbox(2)-28)],label, ...
                'FontSize',18, ...
                'TextColor','black', ...
                'BoxColor',[1 0.65 0], ...
                'BoxOpacity',0.85);
        end
    end

    writeVideo(videoWriter,annotatedFrame);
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

       %% F. Create polished coloured segmentation overlay
    labelRGB = ind2rgb(double(pixelMask)+1,colorMap);

    maskedFrame = I;
    maskPresent = pixelMask > 0;

    % Blend segmentation colours with original frame
    alpha = 0.35;

    for channel = 1:3
        channelData = double(maskedFrame(:,:,channel));
        overlayChannel = 255 * labelRGB(:,:,channel);

        channelData(maskPresent) = ...
            (1-alpha)*channelData(maskPresent) + ...
            alpha*overlayChannel(maskPresent);

        maskedFrame(:,:,channel) = uint8(channelData);
    end

    % Add subtle boundaries around segmented regions
    boundaries = bwperim(maskPresent);

    for channel = 1:3
        channelData = maskedFrame(:,:,channel);
        channelData(boundaries) = 255;
        maskedFrame(:,:,channel) = channelData;
    end

    writeVideo(maskedVideoWriter,maskedFrame);
end

%% Finalize output videos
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
%% LOCAL FUNCTION: BOUNDING BOX IoU

function iou = bboxIoU(boxA,boxB)

    xA = max(boxA(1),boxB(1));
    yA = max(boxA(2),boxB(2));

    xB = min(boxA(1)+boxA(3),boxB(1)+boxB(3));
    yB = min(boxA(2)+boxA(4),boxB(2)+boxB(4));

    intersectionWidth = max(0,xB-xA);
    intersectionHeight = max(0,yB-yA);

    intersectionArea = intersectionWidth*intersectionHeight;

    areaA = boxA(3)*boxA(4);
    areaB = boxB(3)*boxB(4);

    unionArea = areaA+areaB-intersectionArea;

    if unionArea > 0
        iou = intersectionArea/unionArea;
    else
        iou = 0;
    end

end