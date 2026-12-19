classdef TrafficSegmentationAutomation < ...
        vision.labeler.AutomationAlgorithm & ...
        vision.labeler.mixin.Temporal

    properties(Constant)

        Name = 'Traffic Segmentation and Tracking';

        Description = ...
            'Automated nine-class traffic segmentation with persistent vehicle tracking.';

        UserDirections = {
            'Select the video interval to automate.'
            'Run the algorithm to generate pixel-label masks.'
            'Review and correct the generated labels.'
            'Accept the results when satisfied.'
        };

    end

    properties

        % Trained models
        yoloxDetector
        sam
        camvidNet

        % Tracking state
        tracks
        nextTrackID
        maxInvisibleFrames
        assignmentThreshold

        % Tracking history
        frameCount
        totalDetections
        historyFrame
        historyID
        historyBox

    end

    methods

        function isValid = checkLabelDefinition(algObj,labelDef)

    validNames = [
        "Road"
        "Footpath"
        "Building"
        "Tree"
        "Pole"
        "Vehicle"
        "Pedestrian"
        "TrafficLight"
        "Fence"
    ];

    isPixelLabel = strcmpi(string(labelDef.Type),"PixelLabel");

    isValid = isPixelLabel && ...
        any(string(labelDef.Name) == validNames);

end
        function initialize(algObj,I,varargin)

    projectRoot = fileparts(fileparts(fileparts( ...
        mfilename('fullpath'))));

    modelFile = fullfile(projectRoot, ...
        '01_Original_Models','Final_Models.mat');

    assert(isfile(modelFile), ...
        'Trained models file not found.');

    models = load(modelFile, ...
        'yoloxDetector','sam','camvidNet');

    algObj.yoloxDetector = models.yoloxDetector;
    algObj.sam = models.sam;
    algObj.camvidNet = models.camvidNet;

    % Initialize tracking
    algObj.tracks = struct( ...
        'id',{}, ...
        'kalmanFilter',{}, ...
        'bbox',{}, ...
        'age',{}, ...
        'totalVisibleCount',{}, ...
        'consecutiveInvisibleCount',{});

    algObj.nextTrackID = 1;
    algObj.maxInvisibleFrames = 60;
    algObj.assignmentThreshold = 0.65;

    % Initialize counters
    algObj.frameCount = 0;
    algObj.totalDetections = 0;

    algObj.historyFrame = zeros(0,1);
    algObj.historyID = zeros(0,1);
    algObj.historyBox = zeros(0,4);

    fprintf('Traffic segmentation models loaded successfully.\n');

end

        function autoLabels = run(algObj,I)

    % Increment frame counter
    algObj.frameCount = algObj.frameCount + 1;

    [originalHeight,originalWidth,~] = size(I);

    %% A. DeepLab semantic segmentation

    Iresize = imresize(I,[540 960]);

    paddedImage = zeros(720,960,3,'like',Iresize);
    paddedImage(91:630,:,:) = Iresize;

    semanticLabels = semanticseg(paddedImage,algObj.camvidNet);

    semanticCrop = semanticLabels(91:630,:);

    semanticOriginal = imresize( ...
        semanticCrop,[originalHeight originalWidth],'nearest');

    pixelMask = zeros(originalHeight,originalWidth,'uint8');

    pixelMask(semanticOriginal == 'C4') = 1;
    pixelMask(semanticOriginal == 'C5') = 2;
    pixelMask(semanticOriginal == 'C2') = 3;
    pixelMask(semanticOriginal == 'C6') = 4;
    pixelMask(semanticOriginal == 'C3') = 5;
    pixelMask(semanticOriginal == 'C8') = 9;

    %% B. YOLOX object detection

    [boxes,scores,labels] = detect(algObj.yoloxDetector,I);

    algObj.totalDetections = algObj.totalDetections + size(boxes,1);

    %% C. Filter vehicle detections

    vehicleMask = ismember(lower(string(labels)), ...
        ["car","truck","motorcycle"]);

    vehicleBoxes = boxes(vehicleMask,:);
    vehicleScores = scores(vehicleMask);

    if ~isempty(vehicleBoxes)

        [vehicleBoxes,vehicleScores] = ...
            selectStrongestBbox(vehicleBoxes,vehicleScores);

    end

    %% D. Tracking: detection centres

    numberOfDetections = size(vehicleBoxes,1);

    detectionCentres = zeros(numberOfDetections,2);

    for d = 1:numberOfDetections

        b = vehicleBoxes(d,:);

        detectionCentres(d,:) = ...
            [b(1)+b(3)/2,b(2)+b(4)/2];

    end

    %% E. Tracking: predict existing tracks

    numberOfTracks = numel(algObj.tracks);

    predictedBoxes = zeros(numberOfTracks,4);
    predictedCentres = zeros(numberOfTracks,2);

    for t = 1:numberOfTracks

        predictedState = predict( ...
            algObj.tracks(t).kalmanFilter);

        predictedCentres(t,:) = predictedState(1:2)';

        oldBox = algObj.tracks(t).bbox;

        dx = predictedState(1)-(oldBox(1)+oldBox(3)/2);
        dy = predictedState(2)-(oldBox(2)+oldBox(4)/2);

        predictedBoxes(t,:) = ...
            [oldBox(1)+dx,oldBox(2)+dy,oldBox(3),oldBox(4)];

    end

    %% F. Hungarian assignment

    if numberOfTracks > 0 && numberOfDetections > 0

        costMatrix = zeros(numberOfTracks,numberOfDetections);

        for t = 1:numberOfTracks
            for d = 1:numberOfDetections

                distance = norm( ...
                    predictedCentres(t,:) - detectionCentres(d,:));

                scale = max(50,hypot( ...
                    predictedBoxes(t,3),predictedBoxes(t,4)));

                normalisedDistance = distance/scale;

                overlap = algObj.bboxIoU( ...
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
                costMatrix,algObj.assignmentThreshold);

    else

        assignments = zeros(0,2);

        unassignedTracks = (1:numberOfTracks)';
        unassignedDetections = (1:numberOfDetections)';

    end

    %% G. Update matched tracks

    for k = 1:size(assignments,1)

        trackIndex = assignments(k,1);
        detectionIndex = assignments(k,2);

        correct(algObj.tracks(trackIndex).kalmanFilter, ...
            detectionCentres(detectionIndex,:));

        algObj.tracks(trackIndex).bbox = ...
            vehicleBoxes(detectionIndex,:);

        algObj.tracks(trackIndex).age = ...
            algObj.tracks(trackIndex).age + 1;

        algObj.tracks(trackIndex).totalVisibleCount = ...
            algObj.tracks(trackIndex).totalVisibleCount + 1;

        algObj.tracks(trackIndex).consecutiveInvisibleCount = 0;

    end

    %% H. Update unmatched tracks

    for k = 1:numel(unassignedTracks)

        trackIndex = unassignedTracks(k);

        algObj.tracks(trackIndex).bbox = ...
            predictedBoxes(trackIndex,:);

        algObj.tracks(trackIndex).age = ...
            algObj.tracks(trackIndex).age + 1;

        algObj.tracks(trackIndex).consecutiveInvisibleCount = ...
            algObj.tracks(trackIndex).consecutiveInvisibleCount + 1;

    end

    %% I. Create new tracks

    for k = 1:numel(unassignedDetections)

        detectionIndex = unassignedDetections(k);

        centroid = detectionCentres(detectionIndex,:);

        kf = configureKalmanFilter( ...
            'ConstantVelocity',centroid,[200 50],[100 25],25);

        newTrack.id = algObj.nextTrackID;
        newTrack.kalmanFilter = kf;
        newTrack.bbox = vehicleBoxes(detectionIndex,:);
        newTrack.age = 1;
        newTrack.totalVisibleCount = 1;
        newTrack.consecutiveInvisibleCount = 0;

        algObj.tracks(end+1) = newTrack;

        algObj.nextTrackID = algObj.nextTrackID + 1;

    end

    %% J. Remove old tracks

    if ~isempty(algObj.tracks)

        invisibleCounts = ...
            [algObj.tracks.consecutiveInvisibleCount];

        algObj.tracks( ...
            invisibleCounts > algObj.maxInvisibleFrames) = [];

    end

    %% K. Record tracking history

    for t = 1:numel(algObj.tracks)

        if algObj.tracks(t).consecutiveInvisibleCount == 0

            algObj.historyFrame(end+1,1) = algObj.frameCount;

            algObj.historyID(end+1,1) = ...
                algObj.tracks(t).id;

            algObj.historyBox(end+1,:) = ...
                algObj.tracks(t).bbox;

        end

    end

    %% L. SAM object segmentation

    if ~isempty(boxes)

        embeddings = extractEmbeddings(algObj.sam,I);

        for k = 1:size(boxes,1)

            objectLabel = lower(string(labels(k)));

            if ismember(objectLabel, ...
                    ["car","truck","motorcycle"])

                pixelClassID = 6;

            elseif objectLabel == "person"

                pixelClassID = 7;

            elseif objectLabel == "traffic light"

                pixelClassID = 8;

            else

                continue;

            end

            objectMask = segmentObjectsFromEmbeddings( ...
                algObj.sam,embeddings,size(I), ...
                BoundingBox=boxes(k,:));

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

            if ~isequal(size(objectMask), ...
                    [originalHeight originalWidth])

                objectMask = imresize(objectMask, ...
                    [originalHeight originalWidth],'nearest');

            end

            pixelMask(objectMask) = uint8(pixelClassID);

        end

    end

    %% M. Convert mask to categorical labels

    pixelLabelNames = [
        "Road"
        "Footpath"
        "Building"
        "Tree"
        "Pole"
        "Vehicle"
        "Pedestrian"
        "TrafficLight"
        "Fence"
    ];

    autoLabels = categorical( ...
        pixelMask,1:9,pixelLabelNames);

end

              function terminate(algObj)

    %% Export tracking history

    projectRoot = fileparts(fileparts(fileparts( ...
        mfilename('fullpath'))));

    outputFolder = fullfile(projectRoot,'07_Test_Results');

    if ~isfolder(outputFolder)
        mkdir(outputFolder);
    end

    timestamp = char(datetime('now', ...
        'Format','yyyyMMdd_HHmmss'));

    outputFile = fullfile(outputFolder, ...
        ['VideoLabeler_Tracking_' timestamp '.csv']);

    trackingResults = table( ...
        algObj.historyFrame, ...
        algObj.historyID, ...
        algObj.historyBox(:,1), ...
        algObj.historyBox(:,2), ...
        algObj.historyBox(:,3), ...
        algObj.historyBox(:,4), ...
        'VariableNames', ...
        {'Frame','VehicleID','X','Y','Width','Height'});

    writetable(trackingResults,outputFile);

    fprintf('Tracking history exported: %s\n',outputFile);

end
        function iou = bboxIoU(algObj,boxA,boxB)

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

    end

end