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

%% SELECT YOUR OWN TEST VIDEO
[fileName,pathName] = uigetfile( ...
    {'*.mp4;*.avi;*.mov;*.m4v','Video Files'}, ...
    'Select Your Traffic Video');

if isequal(fileName,0)
    disp('Video selection cancelled.');
    return;
end

videoFile = fullfile(pathName,fileName);
videoReader = VideoReader(videoFile);

samplingInterval = 1/videoReader.FrameRate;
numFrames = floor(videoReader.Duration * videoReader.FrameRate);
sampleTimes = (0:numFrames-1) / videoReader.FrameRate;

fprintf('Selected video: %s\n',videoFile);
fprintf('Duration: %.2f seconds\n',videoReader.Duration);
fprintf('FPS: %.2f\n',videoReader.FrameRate);

%% CREATE OUTPUT FOLDERS
[~,videoName,~] = fileparts(videoFile);

resultsRoot = fullfile(projectRoot,'07_Test_Results');
outputFolder = fullfile(resultsRoot,[videoName '_Tracking_Results']);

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
    0   0   0;
    0   1   0;
    1   1   0;
    0.5 0   0.8;
    0.5 0   0.8;
    1   0   0;
    1   0   0;
    0   0   1;
    1   0.5 0;
    0.5 0   0.8];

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
%% G. INITIALISE FULL-FPS VEHICLE TRACKING

trackingReader = VideoReader(videoFile);

trackingVideoFile = fullfile(outputFolder, ...
    [videoName '_Persistent_Tracking.mp4']);

trackingWriter = VideoWriter(trackingVideoFile,'MPEG-4');
trackingWriter.FrameRate = trackingReader.FrameRate;
open(trackingWriter);

maxInvisibleFrames = 60;
assignmentThreshold = 0.65;
nextTrackID = 1;

tracks = struct( ...
    'id',{}, ...
    'kalmanFilter',{}, ...
    'bbox',{}, ...
    'age',{}, ...
    'totalVisibleCount',{}, ...
    'consecutiveInvisibleCount',{});

trackingFrameCount = 0;
totalVehicleDetections = 0;
totalAssignments = 0;

historyFrame = [];
historyID = [];
historyBox = [];

fprintf('\nStarting full-FPS persistent vehicle tracking...\n');

%% PROCESS EVERY VIDEO FRAME

while hasFrame(trackingReader)

    I = readFrame(trackingReader);
    trackingFrameCount = trackingFrameCount + 1;

    [boxes,scores,labels] = detect(yoloxDetector,I);

    labelStrings = lower(string(labels));

    isVehicle = ismember(labelStrings, ...
        ["car","truck","motorcycle"]);

    detectionBoxes = boxes(isVehicle,:);

    if ~isempty(detectionBoxes)
        vehicleScores = scores(isVehicle);

        [detectionBoxes,~] = selectStrongestBbox( ...
            detectionBoxes,vehicleScores, ...
            'OverlapThreshold',0.5);
    end

    totalVehicleDetections = totalVehicleDetections + ...
        size(detectionBoxes,1);

        %% DETECTION CENTRES

    numberOfDetections = size(detectionBoxes,1);
    detectionCentres = zeros(numberOfDetections,2);

    for d = 1:numberOfDetections
        b = detectionBoxes(d,:);
        detectionCentres(d,:) = ...
            [b(1)+b(3)/2, b(2)+b(4)/2];
    end

    %% PREDICT EXISTING TRACK POSITIONS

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

        %% HUNGARIAN ASSIGNMENT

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
                    predictedBoxes(t,:),detectionBoxes(d,:));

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

        %% UPDATE MATCHED TRACKS

    for k = 1:size(assignments,1)

        trackIndex = assignments(k,1);
        detectionIndex = assignments(k,2);

        correct(tracks(trackIndex).kalmanFilter, ...
            detectionCentres(detectionIndex,:));

        tracks(trackIndex).bbox = ...
            detectionBoxes(detectionIndex,:);

        tracks(trackIndex).age = tracks(trackIndex).age + 1;
        tracks(trackIndex).totalVisibleCount = ...
            tracks(trackIndex).totalVisibleCount + 1;

        tracks(trackIndex).consecutiveInvisibleCount = 0;

        totalAssignments = totalAssignments + 1;
    end

        %% UPDATE UNMATCHED TRACKS

    for k = 1:numel(unassignedTracks)

        trackIndex = unassignedTracks(k);

        tracks(trackIndex).bbox = predictedBoxes(trackIndex,:);

        tracks(trackIndex).age = tracks(trackIndex).age + 1;

        tracks(trackIndex).consecutiveInvisibleCount = ...
            tracks(trackIndex).consecutiveInvisibleCount + 1;
    end

        %% CREATE NEW TRACKS

    for k = 1:numel(unassignedDetections)

        detectionIndex = unassignedDetections(k);
        centroid = detectionCentres(detectionIndex,:);

        kf = configureKalmanFilter( ...
            'ConstantVelocity',centroid,[200 50],[100 25],25);

        newTrack.id = nextTrackID;
        newTrack.kalmanFilter = kf;
        newTrack.bbox = detectionBoxes(detectionIndex,:);
        newTrack.age = 1;
        newTrack.totalVisibleCount = 1;
        newTrack.consecutiveInvisibleCount = 0;

        tracks(end+1) = newTrack;
        nextTrackID = nextTrackID + 1;
    end

        %% REMOVE OLD TRACKS

    if ~isempty(tracks)
        invisibleCounts = [tracks.consecutiveInvisibleCount];
        tracks(invisibleCounts > maxInvisibleFrames) = [];
    end

    %% DRAW VEHICLE IDs

    outputFrame = I;
    visibleBoxes = zeros(0,4);
    visibleLabels = {};

    for t = 1:numel(tracks)

        if tracks(t).consecutiveInvisibleCount == 0

            visibleBoxes(end+1,:) = tracks(t).bbox;
            visibleLabels{end+1} = ...
                sprintf('Car %d',tracks(t).id);

            historyFrame(end+1,1) = trackingFrameCount;
            historyID(end+1,1) = tracks(t).id;
            historyBox(end+1,:) = tracks(t).bbox;
        end
    end

    if ~isempty(visibleBoxes)
        outputFrame = insertObjectAnnotation( ...
            outputFrame,'rectangle',visibleBoxes,visibleLabels, ...
            'FontSize',14);
    end

    writeVideo(trackingWriter,outputFrame);

    if mod(trackingFrameCount,30) == 0
        fprintf('Tracking frames: %d | Active tracks: %d | IDs: %d\n', ...
            trackingFrameCount,numel(tracks),nextTrackID-1);
    end

 end  % End full-FPS tracking loop

close(trackingWriter);

fprintf('\nFull-FPS tracking completed.\n');
fprintf('Frames tracked: %d\n',trackingFrameCount);
fprintf('Vehicle detections: %d\n',totalVehicleDetections);
fprintf('Successful assignments: %d\n',totalAssignments);
fprintf('Unique IDs created: %d\n',nextTrackID-1);

%% SAVE TRACKING HISTORY

trackHistory = table( ...
    historyFrame,historyID, ...
    historyBox(:,1),historyBox(:,2), ...
    historyBox(:,3),historyBox(:,4), ...
    'VariableNames', ...
    {'Frame','VehicleID','X','Y','Width','Height'});

writetable(trackHistory, ...
    fullfile(outputFolder,'Vehicle_Tracking_History.csv'));

save(fullfile(outputFolder,'Tracking_Results.mat'), ...
    'trackHistory','totalVehicleDetections', ...
    'totalAssignments','nextTrackID','trackingFrameCount');

fprintf('Tracking history saved successfully.\n');
%% COMBINE SAM SEGMENTATION WITH VEHICLE IDs

maskedReader = VideoReader(maskedVideoFile);

combinedVideoFile = fullfile(outputFolder, ...
    [videoName '_SAM_Persistent_IDs.mp4']);

combinedWriter = VideoWriter(combinedVideoFile,'MPEG-4');
combinedWriter.FrameRate = trackingReader.FrameRate;
open(combinedWriter);

combinedFrameCount = 0;

for sampleTime = sampleTimes



    combinedFrameCount = combinedFrameCount + 1;

    if ~hasFrame(maskedReader)
        break;
    end

    combinedFrame = readFrame(maskedReader);

   sourceFrameNumber = combinedFrameCount;

    frameRows = trackHistory( ...
        trackHistory.Frame == sourceFrameNumber,:);

    if ~isempty(frameRows)

        boxes = [frameRows.X,frameRows.Y, ...
                 frameRows.Width,frameRows.Height];

        labels = arrayfun(@(id) sprintf('Car %d',id), ...
            frameRows.VehicleID,'UniformOutput',false);

        combinedFrame = insertObjectAnnotation( ...
            combinedFrame,'rectangle',boxes,labels, ...
            'FontSize',14);
    end

    writeVideo(combinedWriter,combinedFrame);
end

close(combinedWriter);

fprintf('Combined SAM + persistent ID video saved:\n%s\n', ...
    combinedVideoFile);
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

function overlap = bboxIoU(boxA,boxB)

    x1 = max(boxA(1),boxB(1));
    y1 = max(boxA(2),boxB(2));

    x2 = min(boxA(1)+boxA(3),boxB(1)+boxB(3));
    y2 = min(boxA(2)+boxA(4),boxB(2)+boxB(4));

    intersectionWidth = max(0,x2-x1);
    intersectionHeight = max(0,y2-y1);

    intersectionArea = intersectionWidth*intersectionHeight;

    areaA = boxA(3)*boxA(4);
    areaB = boxB(3)*boxB(4);

    unionArea = areaA+areaB-intersectionArea;

    if unionArea <= 0
        overlap = 0;
    else
        overlap = intersectionArea/unionArea;
    end
end