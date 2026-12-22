function dbrainseg_thalamus(subjectDir, subjectName, resolution, atlasMeshFileName, compressionLUTfileName, K, optimizerType, atlasDumpFileName, FSpath, scaleMode, dtiWeight, maxTotalIterations, deformationIterations, useSynthWarpInitialization, enableMeshUpdate)
if ~strcmp(scaleMode, 'single') && ~strcmp(scaleMode, 'multi') && ~strcmp(scaleMode, 'sh6')
    error('scaleMode must be single, multi, or sh6');
end
if nargin < 11 || isempty(dtiWeight), dtiWeight = 1; end
if nargin < 12 || isempty(maxTotalIterations), maxTotalIterations = 20; end
if nargin < 13 || isempty(deformationIterations), deformationIterations = 30; end
if nargin < 14 || isempty(useSynthWarpInitialization), useSynthWarpInitialization = true; end
if nargin < 15 || isempty(enableMeshUpdate), enableMeshUpdate = true; end
if ~isscalar(dtiWeight) || ~isfinite(dtiWeight) || dtiWeight < 0
    error('dtiWeight must be a finite nonnegative scalar');
end
if ~isscalar(maxTotalIterations) || maxTotalIterations < 1 || maxTotalIterations ~= floor(maxTotalIterations)
    error('maxTotalIterations must be a positive integer');
end
if ~isscalar(deformationIterations) || deformationIterations < 0 || deformationIterations ~= floor(deformationIterations)
    error('deformationIterations must be a nonnegative integer');
end

codeRoot = fullfile(fileparts(mfilename('fullpath')), 'dependencies');
addpath(fullfile(codeRoot, 'matlab'));
addpath(fullfile(codeRoot, 'libs'));
addpath(fullfile(codeRoot, 'matlab', 'HippoSF'));
addpath(fullfile(codeRoot, 'gems', 'Matlab'));
addpath(fullfile(codeRoot, 'gems', 'build', 'bin'));

DEBUG=1;
isdeployed=1;
FAST=0;

THALAMUS_VERBOSE=0;
FSpath = [FSpath '/fs_run_from_mcr ' FSpath '/'];

THlabelLeft=10;
THlabelRight=49;
DElabelLeft=28;
DElabelRight=60;

kvlClear;

inputdir=[subjectDir '/' subjectName '/'];
if ~enableMeshUpdate
    tempdir=[inputdir '/segmentation_fixed_mesh/'];
elseif ~useSynthWarpInitialization
    if strcmp(scaleMode, 'single')
        tempdir=[inputdir '/segmentation_single_scale_no_synth_warp/'];
    else
        tempdir=[inputdir '/segmentation_no_synth_warp/'];
    end
elseif strcmp(scaleMode, 'single')
    tempdir=[inputdir '/segmentation_single_scale/'];
elseif strcmp(scaleMode, 'sh6')
    tempdir=[inputdir '/segmentation_sh6/'];
else
    tempdir=[inputdir '/segmentation/'];
end

if exist(tempdir,'dir')==0
    mkdir(tempdir);
end

copyfile([inputdir '/synth.mgz'], [tempdir '/synth.mgz']);
copyfile([inputdir '/wm.mgz'], [tempdir '/wm.mgz']);

cd(tempdir);

system(['cp ' atlasDumpFileName ' ./imageDump.mgz']);

targetRegFileName=[tempdir '/THDEbinaryMask.mgz'];
targetRegFileNameCropped=[tempdir '/THDEbinaryMask_autoCropped.mgz'];
ASEG=myMRIread([tempdir '/synth.mgz'],0,tempdir);
TARGETREG=ASEG;
TARGETREG.vol=255*double(ASEG.vol==THlabelLeft | ASEG.vol==THlabelRight | ASEG.vol==DElabelLeft | ASEG.vol==DElabelRight);
myMRIwrite(TARGETREG,targetRegFileName,'float',tempdir);

aux=myMRIread(targetRegFileName,0,tempdir);
[aux.vol,cropping]=cropLabelVol(aux.vol,6);
shift=aux.vox2ras0(1:3,1:3)*[cropping(2)-1; cropping(1)-1; cropping(3)-1];
aux.vox2ras0(1:3,4)=aux.vox2ras0(1:3,4)+shift;
aux.vox2ras1(1:3,4)=aux.vox2ras1(1:3,4)+shift;
aux.vox2ras(1:3,4)=aux.vox2ras(1:3,4)+shift;
aux.tkrvox2ras=[];
myMRIwrite(aux,targetRegFileNameCropped,'float',tempdir);

if 1==1
    aux=myMRIread(targetRegFileNameCropped,0,tempdir);
    strel=createSphericalStrel(1);
    aux.vol=255*double(imerode(imdilate(aux.vol>0,strel),strel));
    myMRIwrite(aux,targetRegFileNameCropped,'float',tempdir);
end

cmd=[FSpath '/mri_robust_register --mov imageDump.mgz  --dst ' targetRegFileNameCropped ...
    ' -lta trash.lta --mapmovhdr imageDump_coregistered.mgz  --sat 50'];
if THALAMUS_VERBOSE, status=system(cmd); else, status=system([cmd '  >/dev/null']);  end
if status~=0, error('Problem with mri_robust_register'); end
system('mv imageDump_coregistered.mgz imageDump.mgz' );

cmd=[FSpath '/mri_robust_register --mov imageDump.mgz  --dst ' targetRegFileNameCropped ...
    ' -lta trash.lta --mapmovhdr imageDump_coregistered.mgz --affine --sat 50'];
if THALAMUS_VERBOSE, status=system(cmd); else, status=system([cmd '  >/dev/null']);  end
if status~=0, error('Problem with mri_robust_register'); end
system('mv imageDump_coregistered.mgz imageDump.mgz' );

ASEGbackup=ASEG;

list2kill=[];
for k=1:length(list2kill)
    ASEG.vol(ASEG.vol==list2kill(k))=0;
end

ASEG.vol(ASEG.vol==0)=1;

ASEGmod=ASEG;
myMRIwrite(ASEGmod,'asegMod.mgz','float',tempdir);

ASEG_TH_DE=ASEG;
ASEG_TH_DE.vol(ASEG_TH_DE.vol==DElabelLeft)=THlabelLeft;
ASEG_TH_DE.vol(ASEG_TH_DE.vol==DElabelRight)=THlabelRight;
myMRIwrite(ASEG_TH_DE,'aseg_TH_DE.mgz','float',tempdir);

asegFileName = [tempdir '/' subjectName '/synth.mgz'];
boundingFileName = [tempdir 'imageDump.mgz'];
meshCollectionFileName = atlasMeshFileName;
compressionLookupTableFileName =compressionLUTfileName;

[ FreeSurferLabels, names, colors ] = kvlReadCompressionLookupTable( compressionLookupTableFileName );

[ synIm, transform ] = kvlReadCroppedImage( 'aseg_TH_DE.mgz', boundingFileName );
synImBuffer = kvlGetImageBuffer( synIm );
synSize = size( synImBuffer );
if ~isdeployed && DEBUG>0
    figure
    showImage( synIm )
    title('Synthetic Image')
end

meshCollection = kvlReadMeshCollection( meshCollectionFileName );
kvlTransformMeshCollection( meshCollection, transform );
kvlSetKOfMeshCollection( meshCollection, K );

mesh = kvlGetMesh( meshCollection, -1 );
originalNodePositions = kvlGetMeshNodePositions( mesh );
originalAlphas = kvlGetAlphasInMeshNodes( mesh );

 FreeSurferLabelGroups=[];
 FreeSurferLabelGroups{end+1}={'Unknown','CSF'};
 FreeSurferLabelGroups{end+1}={'Left-Cerebral-White-Matter','Right-Cerebral-White-Matter','Left-ThalNuc-R','Right-ThalNuc-R',...
     'Left-Tract-af','Left-Tract-cst','Left-Tract-cbp','Right-Tract-cbp','Right-Tract-ilf','Left-Tract-ilf','Left-Tract-fx',...
     'Left-Tract-ac','Right-Tract-ac','Right-Tract-fx','Left-Tract-splenium','Right-Tract-splenium','Right-Tract-or','Left-Tract-or',...
     'Right-Tract-uf','Left-Tract-uf','Right-Tract-atr','Left-Tract-atr','Left-Tract-mdlf','Right-Tract-af','Right-Tract-cst','Left-Tract-bodyp',...
     'Right-Tract-bodyp','Right-Tract-mdlf','Left-Tract-bodyt','Right-Tract-bodyt','Right-Tract-slf3','Left-Tract-bodyc',...
     'Right-Tract-bodyc','Right-Tract-cbd','Left-Tract-cbd','Left-Tract-slf2','Right-Tract-slf2','Left-Tract-slf3','Left-Tract-fat',...
     'Right-Tract-fat','Left-Tract-bodym','Right-Tract-bodym','Right-Tract-slf1','Left-Tract-slf1','Tract-mcp','Right-Tract-emc',...
     'Left-Tract-emc','Left-Tract-bodyf','Right-Tract-bodyf'};
 FreeSurferLabelGroups{end+1}={'Left-Cerebral-Cortex','Right-Cerebral-Cortex','Left-Hippocampus','Right-Hippocampus','Left-Amygdala','Right-Amygdala'};
 FreeSurferLabelGroups{end+1}={'Left-Cerebellum-Cortex','Right-Cerebellum-Cortex'};
 FreeSurferLabelGroups{end+1}={'Left-Cerebellum-White-Matter','Right-Cerebellum-White-Matter'};
 FreeSurferLabelGroups{end+1}={'4th-Ventricle','Right-Lateral-Ventricle','Left-Lateral-Ventricle','3rd-Ventricle','Left-Inf-Lat-Vent','Right-Inf-Lat-Vent','Right-choroid-plexus','Left-choroid-plexus'};
 FreeSurferLabelGroups{end+1}={'Right-Putamen','Left-Putamen'};
 FreeSurferLabelGroups{end+1}={'Right-Pallidum','Left-Pallidum'};
 FreeSurferLabelGroups{end+1}={'Left-Accumbens-area','Right-Accumbens-area'};
 FreeSurferLabelGroups{end+1}={'Left-Caudate','Right-Caudate'};
 FreeSurferLabelGroups{end+1}={'Brain-Stem'};
 FreeSurferLabelGroups{end+1}={'Left-VentralDC','Left-ThalNuc-L-Sg','Left-ThalNuc-LGN','Left-ThalNuc-MGN',...
     'Left-ThalNuc-MV(Re)','Left-ThalNuc-Pf','Left-ThalNuc-CM','Left-ThalNuc-LP','Left-ThalNuc-VLa','Left-ThalNuc-VPL','Left-ThalNuc-VLp',...
     'Left-ThalNuc-VM','Left-ThalNuc-CeM','Left-ThalNuc-Pc','Left-ThalNuc-CL','Left-ThalNuc-VA',...
     'Left-ThalNuc-AV','Left-ThalNuc-VAmc','Left-ThalNuc-Pt','Left-ThalNuc-LD','Left-ThalNuc-PuA',...
     'Left-ThalNuc-PuI','Left-ThalNuc-PuL','Left-ThalNuc-PuMm','Left-ThalNuc-PuMl','Left-ThalNuc-MDl','Left-ThalNuc-MDm'};
 FreeSurferLabelGroups{end+1}={'Right-VentralDC','Right-ThalNuc-L-Sg','Right-ThalNuc-LGN','Right-ThalNuc-MGN',...
     'Right-ThalNuc-MV(Re)','Right-ThalNuc-Pf','Right-ThalNuc-CM','Right-ThalNuc-LP','Right-ThalNuc-VLa',...
     'Right-ThalNuc-VPL','Right-ThalNuc-VLp','Right-ThalNuc-VM','Right-ThalNuc-CeM','Right-ThalNuc-Pc',...
     'Right-ThalNuc-CL','Right-ThalNuc-VA','Right-ThalNuc-AV','Right-ThalNuc-VAmc',...
     'Right-ThalNuc-Pt','Right-ThalNuc-LD','Right-ThalNuc-PuA','Right-ThalNuc-PuI','Right-ThalNuc-PuL',...
     'Right-ThalNuc-PuMm','Right-ThalNuc-PuMl','Right-ThalNuc-MDl','Right-ThalNuc-MDm'};

sameGaussianParameters=[];
for g=1:length(FreeSurferLabelGroups)
    sameGaussianParameters{end+1} = [];
    for FreeSurferLabel =  FreeSurferLabelGroups{g}
        sameGaussianParameters{end} = [ sameGaussianParameters{end} FreeSurferLabels( find( strcmp( FreeSurferLabel, cellstr( names ) ) ) ) ];
    end
    if isempty(sameGaussianParameters{end})
        sameGaussianParameters=sameGaussianParameters(1:end-1);
    end
end

cheatingMeans=zeros(length( sameGaussianParameters),1);
cheatingVariances=0.01*ones(length( sameGaussianParameters),1);
for l=1:length(sameGaussianParameters)
    label= sameGaussianParameters{l}(1);
    if label>=8100 && label<8200,  cheatingMeans(l)=THlabelLeft;
    elseif label>=8200,  cheatingMeans(l)=THlabelRight;
    elseif label==0, cheatingMeans(l)=1;
    else cheatingMeans(l)=label;
    end
end

[ reducedAlphas, reducingLookupTable ] = kvlReduceAlphas( originalAlphas, compressionLookupTableFileName, sameGaussianParameters );
if ( max( abs( sum( reducedAlphas, 2 ) - 1 ) ) > 1e-5 )
    error( 'The vector of prior probabilities in the mesh nodes must always sum to one over all classes' )
end

kvlSetAlphasInMeshNodes( mesh, reducedAlphas )

for l = 1 : size(reducedAlphas,2)    
    if l==1
        sillyAlphas=zeros([size(reducedAlphas,1),2],'single');
        sillyAlphas(:,1)=reducedAlphas(:,1);
        sillyAlphas(:,2)=1-sillyAlphas(:,1);
        kvlSetAlphasInMeshNodes( mesh, sillyAlphas )
        prior = kvlRasterizeAtlasMesh( mesh, synSize);
        kvlSetAlphasInMeshNodes( mesh, reducedAlphas )
        sumpriors=prior(:,:,:,1);
    else
        prior = kvlRasterizeAtlasMesh( mesh, synSize, l-1 );
        sumpriors=sumpriors+prior;        
    end
end
MASK=imerode(sum(single( sumpriors / 65535 ),4)>0.99,createSphericalStrel(3));

cheatingImageBuffer=synImBuffer;
cheatingImageBuffer(~MASK)=0;
cheatingImage = kvlCreateImage( cheatingImageBuffer );

if ~isdeployed && DEBUG>0
    priors = kvlRasterizeAtlasMesh( mesh, synSize );
    figure
    for cheatingLabel = 1 : size( reducedAlphas, 2 )
        subplot( 4, 4, cheatingLabel )
        showImage( priors( :, :, :, cheatingLabel ) )
    end
    title('Priors for segmentation of fake intensity image')
end

if ~isdeployed && DEBUG>0
    figure
    showImage( cheatingImage, [], [ 0 110 ] )
    title('Fake intensity image to initialize atlas deformation')
end

if useSynthWarpInitialization
meshSmoothingSigmas = [ 3.0 2.0]';
maxIt=[300,150];

numberOfMultiResolutionLevels = length( meshSmoothingSigmas );

time_ref_cheat_optimization=clock;

historyOfMinLogLikelihoodTimesPrior = [ 1/eps ];

for multiResolutionLevel = 1 : numberOfMultiResolutionLevels
    
    kvlSetAlphasInMeshNodes( mesh, reducedAlphas )
    meshSmoothingSigma = meshSmoothingSigmas( multiResolutionLevel );
    fprintf( 'Smoothing mesh collection with kernel size %f ...', meshSmoothingSigma )
    kvlSmoothMeshCollection( meshCollection, meshSmoothingSigma )
    fprintf( 'done\n' )

    if ~isdeployed && DEBUG>0
        figure
        priors = kvlRasterizeAtlasMesh( mesh, synSize );
        for cheatingLabel = 1 : size( reducedAlphas, 2 )
            subplot( 4, 4, cheatingLabel )
            showImage( priors( :, :, :, cheatingLabel ) )
        end
        title('Smoothed priors')
    end
    
    if ( exist( 'cheatingOptimizer', 'var' ) == 1 )
        kvlClear( cheatingOptimizer );
        kvlClear( cheatingCalculator );
    end

    cheatingCalculator = kvlGetCostAndGradientCalculator('AtlasMeshToIntensityImage',...
        cheatingImage, 'Sliding',transform,cheatingMeans,cheatingVariances,ones(size(cheatingMeans)),ones(size(cheatingMeans)));
    
    verbose=1;
    maximalDeformationStopCriterion=1e-10;
    lineSearchMaximalDeformationIntervalStopCriterion=1e-10;
    maximumNumberOfDeformationIterations=1000;
    BFGSMaximumMemoryLength=12;
    
    cheatingOptimizer = kvlGetOptimizer( optimizerType, mesh, cheatingCalculator, ...
        'Verbose', verbose, ...
        'MaximalDeformationStopCriterion', maximalDeformationStopCriterion, ...
        'LineSearchMaximalDeformationIntervalStopCriterion', ...
        lineSearchMaximalDeformationIntervalStopCriterion, ...
        'MaximumNumberOfIterations', maximumNumberOfDeformationIterations, ...
        'BFGS-MaximumMemoryLength', BFGSMaximumMemoryLength );
    
    relativeChangeInCostStopCriterion = 1e-10;
    maxpuin=maxIt(multiResolutionLevel);
    if FAST>0
        maxpuin=20;
    end

    for positionUpdatingIterationNumber = 1 : maxpuin
        if THALAMUS_VERBOSE>0 || mod(positionUpdatingIterationNumber,10)==1
            disp(['Resolution ' num2str(multiResolutionLevel) ', iteration ' num2str(positionUpdatingIterationNumber)]);
        end
        maximalDeformation=0;
        try
            tic
            [ minLogLikelihoodTimesPrior, maximalDeformation ] = kvlStepOptimizer( cheatingOptimizer );
            elapsedTime = toc;
            if THALAMUS_VERBOSE
                disp( [ 'Did one deformation step of max. ' num2str( maximalDeformation )  ' voxels in ' num2str( elapsedTime ) ' seconds' ] )
                minLogLikelihoodTimesPrior
            end
        end
        if isnan(minLogLikelihoodTimesPrior)
            error('lhood is nan');
        end
        
        historyOfMinLogLikelihoodTimesPrior = [ historyOfMinLogLikelihoodTimesPrior; minLogLikelihoodTimesPrior ];
        
        if ( ( maximalDeformation <= maximalDeformationStopCriterion ) | ...
                abs(( ( historyOfMinLogLikelihoodTimesPrior( end-1 ) - historyOfMinLogLikelihoodTimesPrior( end ) ) ...
                / historyOfMinLogLikelihoodTimesPrior( end ))) < relativeChangeInCostStopCriterion   )
            break;
        end
        
        if ~isdeployed && DEBUG>0
            subplot( 2, 2, 3 )
            showImage( kvlRasterizeAtlasMesh( mesh, synSize, 1 ) );
            title('Current atlas deformation')
            subplot( 2, 2, 4 )
            plot( historyOfMinLogLikelihoodTimesPrior( 2 : end ) )
            title('History of Log-lhood + Log-prior')
            drawnow
        end
    end
end
kvlClear( cheatingOptimizer )
kvlClear( cheatingCalculator )

disp(['Fitting mesh to synthetic image from ASEG took ' num2str(etime(clock,time_ref_cheat_optimization)) ' seconds']);

if positionUpdatingIterationNumber==1
    error('Fitting mesh to synthetic image resulted in no deformation')
end

kvlSetAlphasInMeshNodes( mesh, originalAlphas )
updatedNodePositions = kvlGetMeshNodePositions( mesh );
else
    fprintf('Skipping SynthSeg-guided mesh deformation; using affine atlas initialization\n');
    kvlSetAlphasInMeshNodes(mesh, originalAlphas);
    updatedNodePositions = originalNodePositions;
end
kvlSetMeshCollectionPositions( meshCollection, ...
    originalNodePositions, ...
    updatedNodePositions );

if ~isdeployed && DEBUG>0
    figure
    originalPositionColorCodedPriors = ...
        kvlColorCodeProbabilityImages( kvlRasterizeAtlasMesh( kvlGetMesh( meshCollection, -1 ), synSize ), colors );
    updatedPositionColorCodedPriors = ...
        kvlColorCodeProbabilityImages( kvlRasterizeAtlasMesh( kvlGetMesh( meshCollection, 0 ), synSize ), colors );
    for i=1:20
        subplot(1,3,1)
        showImage( cheatingImage ), title('Cheating image')
        subplot(1,3,2)
        showImage( cheatingImage ), title('Cheating image')
        subplot(1,3,3)
        showImage( originalPositionColorCodedPriors ), title('Prior before deformation')
        pause(.5)
        subplot(1,3,1)
        showImage( originalPositionColorCodedPriors ), title('Prior before deformation')
        subplot(1,3,2)
        showImage( updatedPositionColorCodedPriors ), title('Prior after deformation')
        subplot(1,3,3)
        showImage( updatedPositionColorCodedPriors ), title('Prior after deformation')
        pause( .5 )
    end
end

transformMatrix = double(kvlGetTransformMatrix( transform ));
inverseTransform = kvlCreateTransform( inv( transformMatrix ) );
kvlTransformMeshCollection( meshCollection, inverseTransform );
kvlWriteMeshCollection( meshCollection, 'warpedOriginalMesh.txt' );

kvlClear
close all

meshCollectionFileName = 'warpedOriginalMesh.txt.gz';

if strcmp(scaleMode, 'sh6')
    featureCount = 6;
else
    featureCount = 15;
end
sh = MRIread('wm.mgz');
data = sh.vol;
[x, y, z, ~] = size(data);
comp_names = {'1', '2', '3', '4', '5', '6', '7','8','9','10','11','12','13','14','15'};

for i = 1:featureCount
    single_comp = squeeze(data(:,:,:,i));
    out = sh;
    out.vol = single_comp;
    out.fspec = sprintf('dti_sh_%s.mgz', comp_names{i});
    MRIwrite(out, out.fspec);
    fprintf('Saved: %s\n', out.fspec);
end

margin=15;

for i = 1:featureCount
    filename = sprintf('dti_sh_%d.mgz', i);
    image{i} = myMRIread(filename);
end
L = ASEG_TH_DE;
[~,cropping]=cropLabelVol(L.vol==THlabelLeft | L.vol==THlabelRight,round(margin/mean(image{1}.volres)));
Lcrop = applyCropping(L.vol, cropping);
for i = 1:featureCount
    image_crop{i} = applyCropping(image{i}.vol, cropping);
end
offsetVox=[cropping(2)-1;cropping(1)-1;cropping(3)-1;0];
RAScorner=L.vox2ras0*offsetVox;
vox2ras0New=[ L.vox2ras0(:,1:3)  L.vox2ras0(:,4)+RAScorner];

for i = 1:featureCount
    I = L;
    I.vol = image_crop{i};
    I.vox2ras0 = vox2ras0New;   
    outname = sprintf('crop_%d.mgz', i);
    myMRIwrite(I, 'temp.mgz', 'float', tempdir);
    cmd = [FSpath '/mri_convert temp.mgz ' outname ...
           ' -odt float -rt cubic -vs ' num2str(resolution) ' ' ...
           num2str(resolution) ' ' num2str(resolution)];
    system([cmd ' >/dev/null']);
    delete temp.mgz
end

system([FSpath '/mri_binarize --i aseg_TH_DE.mgz --min 1.5 --dilate 2 --o asegModBinDilated.mgz >/dev/null']);
system([FSpath '/mri_convert asegModBinDilated.mgz asegModBinDilatedResampled.mgz -odt float -rt nearest -rl crop_1.mgz >/dev/null']);
for i = 1:featureCount
    iname = sprintf('crop_%d.mgz', i);
    oname = sprintf('crop_%d.mgz', i);
    cmd = [FSpath '/mri_mask -T 0.5 ' iname ' asegModBinDilatedResampled.mgz ' oname ' >/dev/null'];
    system(cmd);
end

cropImage = cell(featureCount,1);
cropBuffer = cell(featureCount,1);
for i = 1:featureCount
    cropName = sprintf('crop_%d.mgz', i);
    [cropImage{i}, transform] = kvlReadCroppedImage(cropName, boundingFileName);
end

for i = 1:featureCount
    cropBuffer{i} = kvlGetImageBuffer(cropImage{i});
end
imageSize = size(cropBuffer{1});

meshCollection = kvlReadMeshCollection( meshCollectionFileName );
kvlTransformMeshCollection( meshCollection, transform );
kvlSetKOfMeshCollection( meshCollection, K );

mesh = kvlGetMesh( meshCollection, 0 );

alphas = kvlGetAlphasInMeshNodes( mesh );
nlabels = size(alphas,2);
for l = 1 : nlabels
    
    if l==1
        sillyAlphas=zeros([size(originalAlphas,1),2],'single');
        sillyAlphas(:,1)=originalAlphas(:,1);
        sillyAlphas(:,2)=1-sillyAlphas(:,1);
        kvlSetAlphasInMeshNodes( mesh, sillyAlphas )
        prior = kvlRasterizeAtlasMesh( mesh, imageSize);
        kvlSetAlphasInMeshNodes( mesh, originalAlphas )
        sumpriors=prior(:,:,:,1);

    else
       
        prior = kvlRasterizeAtlasMesh( mesh, imageSize, l-1 );
        sumpriors=sumpriors+prior;
    end
end

mask = imerode(single( sumpriors / 65535 ) > 0.99,createSphericalStrel(3));
maskIndices = find( mask );
numPoints = numel(maskIndices);

cropBufferMat = zeros(numel(maskIndices), featureCount);
for i = 1:featureCount
    cropBufferMat(:,i) = cropBuffer{i}(maskIndices);
end

for i = 1:featureCount
    cropBuffer{i}( find( ~mask ) ) = 0;
    kvlSetImageBuffer(cropImage{i}, cropBuffer{i});
    cropBuffer{i} = kvlGetImageBuffer(cropImage{i});
end
FreeSurferLabelGroups=[];
FreeSurferLabelGroups{end+1}={'Unknown'};
FreeSurferLabelGroups{end+1}={'Left-Cerebral-White-Matter','Right-Cerebral-White-Matter'};
FreeSurferLabelGroups{end+1}={'Left-Cerebellum-White-Matter', 'Right-Cerebellum-White-Matter'};
FreeSurferLabelGroups{end+1}={'Left-Cerebellum-Cortex','Right-Cerebellum-Cortex'};
FreeSurferLabelGroups{end+1}={'Left-Cerebral-Cortex','Right-Cerebral-Cortex','Left-Hippocampus','Right-Hippocampus',...
    'Left-Amygdala','Right-Amygdala', 'Left-Caudate', 'Right-Caudate', 'Right-Putamen', ...
    'Left-Putamen', 'Right-Pallidum', 'Left-Pallidum', 'Left-Accumbens-area', 'Right-Accumbens-area'};
FreeSurferLabelGroups{end+1}={'CSF','Right-choroid-plexus','Left-choroid-plexus','4th-Ventricle','Right-Lateral-Ventricle','Left-Lateral-Ventricle','3rd-Ventricle','Left-Inf-Lat-Vent','Right-Inf-Lat-Vent'};
FreeSurferLabelGroups{end+1}={'Brain-Stem'};
FreeSurferLabelGroups{end+1}={'Left-VentralDC'};
FreeSurferLabelGroups{end+1}={'Right-VentralDC'};

FreeSurferLabelGroups{end+1}={'Left-ThalNuc-AV'};
FreeSurferLabelGroups{end+1}={'Left-ThalNuc-CeM','Left-ThalNuc-Pf','Left-ThalNuc-Pc','Left-ThalNuc-CM','Left-ThalNuc-MV(Re)','Left-ThalNuc-Pt'};
FreeSurferLabelGroups{end+1}={'Left-ThalNuc-VPL'};
FreeSurferLabelGroups{end+1}={'Left-ThalNuc-MDl','Left-ThalNuc-MDm','Left-ThalNuc-CL',...
    'Left-ThalNuc-VLa','Left-ThalNuc-VLp','Left-ThalNuc-VM','Left-ThalNuc-VA','Left-ThalNuc-VAmc','Left-ThalNuc-LD','Left-ThalNuc-LP'};
FreeSurferLabelGroups{end+1}={'Left-ThalNuc-LGN'};
FreeSurferLabelGroups{end+1}={'Left-ThalNuc-MGN'};
FreeSurferLabelGroups{end+1}={'Left-ThalNuc-PuA'};
FreeSurferLabelGroups{end+1}={'Left-ThalNuc-PuMm','Left-ThalNuc-L-Sg','Left-ThalNuc-PuMl'};
FreeSurferLabelGroups{end+1}={'Left-ThalNuc-PuL','Left-ThalNuc-PuI'};
FreeSurferLabelGroups{end+1}={'Left-ThalNuc-R'};

FreeSurferLabelGroups{end+1}={'Right-ThalNuc-AV'};
FreeSurferLabelGroups{end+1}={'Right-ThalNuc-CeM','Right-ThalNuc-Pf','Right-ThalNuc-Pc','Right-ThalNuc-CM','Right-ThalNuc-Pt', 'Right-ThalNuc-MV(Re)'};
FreeSurferLabelGroups{end+1}={'Right-ThalNuc-VPL'};
FreeSurferLabelGroups{end+1}={'Right-ThalNuc-MDl', 'Right-ThalNuc-MDm', 'Right-ThalNuc-CL',...
    'Right-ThalNuc-VLa','Right-ThalNuc-VLp','Right-ThalNuc-VM','Right-ThalNuc-VA','Right-ThalNuc-VAmc','Right-ThalNuc-LD','Right-ThalNuc-LP'};
FreeSurferLabelGroups{end+1}={'Right-ThalNuc-LGN'};
FreeSurferLabelGroups{end+1}={'Right-ThalNuc-MGN'};
FreeSurferLabelGroups{end+1}={'Right-ThalNuc-PuA'};
FreeSurferLabelGroups{end+1}={'Right-ThalNuc-PuMm', 'Right-ThalNuc-L-Sg','Right-ThalNuc-PuMl'};
FreeSurferLabelGroups{end+1}={'Right-ThalNuc-PuL', 'Right-ThalNuc-PuI'};
FreeSurferLabelGroups{end+1}={'Right-ThalNuc-R'};
FreeSurferLabelGroups{end+1}={'Right-Tract-cst'};
FreeSurferLabelGroups{end+1}={'Left-Tract-cst'};

FreeSurferLabelGroups{end+1} = {'Left-Tract-af'};
FreeSurferLabelGroups{end+1} = {'Left-Tract-cbp'};
FreeSurferLabelGroups{end+1} = {'Right-Tract-cbp'};
FreeSurferLabelGroups{end+1} = {'Right-Tract-ilf'};
FreeSurferLabelGroups{end+1} = {'Left-Tract-ilf'};
FreeSurferLabelGroups{end+1} = {'Left-Tract-fx'};
FreeSurferLabelGroups{end+1} = {'Left-Tract-ac'};
FreeSurferLabelGroups{end+1} = {'Right-Tract-ac'};
FreeSurferLabelGroups{end+1} = {'Right-Tract-fx'};
FreeSurferLabelGroups{end+1} = {'Left-Tract-splenium'};
FreeSurferLabelGroups{end+1} = {'Right-Tract-splenium'};
FreeSurferLabelGroups{end+1} = {'Right-Tract-or'};
FreeSurferLabelGroups{end+1} = {'Left-Tract-or'};
FreeSurferLabelGroups{end+1} = {'Right-Tract-uf'};
FreeSurferLabelGroups{end+1} = {'Left-Tract-uf'};

FreeSurferLabelGroups{end+1} = {'Right-Tract-atr'};
FreeSurferLabelGroups{end+1} = {'Left-Tract-atr'};

FreeSurferLabelGroups{end+1} = {'Left-Tract-mdlf'};
FreeSurferLabelGroups{end+1} = {'Right-Tract-af'};
FreeSurferLabelGroups{end+1} = {'Left-Tract-bodyp'};
FreeSurferLabelGroups{end+1} = {'Right-Tract-bodyp'};
FreeSurferLabelGroups{end+1} = {'Right-Tract-mdlf'};
FreeSurferLabelGroups{end+1} = {'Left-Tract-bodyt'};
FreeSurferLabelGroups{end+1} = {'Right-Tract-bodyt'};
FreeSurferLabelGroups{end+1} = {'Right-Tract-slf3'};
FreeSurferLabelGroups{end+1} = {'Left-Tract-bodyc'};
FreeSurferLabelGroups{end+1} = {'Right-Tract-bodyc'};
FreeSurferLabelGroups{end+1} = {'Right-Tract-cbd'};
FreeSurferLabelGroups{end+1} = {'Left-Tract-cbd'};
FreeSurferLabelGroups{end+1} = {'Left-Tract-slf2'};
FreeSurferLabelGroups{end+1} = {'Right-Tract-slf2'};
FreeSurferLabelGroups{end+1} = {'Left-Tract-slf3'};
FreeSurferLabelGroups{end+1} = {'Left-Tract-fat'};
FreeSurferLabelGroups{end+1} = {'Right-Tract-fat'};
FreeSurferLabelGroups{end+1} = {'Left-Tract-bodym'};
FreeSurferLabelGroups{end+1} = {'Right-Tract-bodym'};
FreeSurferLabelGroups{end+1} = {'Right-Tract-slf1'};
FreeSurferLabelGroups{end+1} = {'Left-Tract-slf1'};
FreeSurferLabelGroups{end+1} = {'Tract-mcp'};
FreeSurferLabelGroups{end+1} = {'Right-Tract-emc'};
FreeSurferLabelGroups{end+1} = {'Left-Tract-emc'};
FreeSurferLabelGroups{end+1} = {'Left-Tract-bodyf'};
FreeSurferLabelGroups{end+1} = {'Right-Tract-bodyf'};

numberOfComponentsPerClass=[1,3,3,1,1,1,2,2,2,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,2,2,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1];
componentToClassMap=[1, 2, 2, 2, 3, 3, 3, 4, 5, 6, 7, 7, 8, 8, 9, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 30, 31, 31, 32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70,71,72,73,74];

nClass = max(componentToClassMap);
classToComponentMap = cell(nClass, 1);
for compIdx = 1:length(componentToClassMap)
    classIdx = componentToClassMap(compIdx);
    classToComponentMap{classIdx}(end+1) = compIdx;
end
totalComponents=sum(numberOfComponentsPerClass);

sameGaussianParameters=[];
for g=1:length(FreeSurferLabelGroups)
    sameGaussianParameters{end+1} = [];
    for FreeSurferLabel =  FreeSurferLabelGroups{g}
        sameGaussianParameters{end} = [ sameGaussianParameters{end} FreeSurferLabels( find( strcmp( FreeSurferLabel, cellstr( names ) ) ) ) ];
    end
    if isempty(sameGaussianParameters{end})
        sameGaussianParameters=sameGaussianParameters(1:end-1);
    end
end
numberOfClasses=length(sameGaussianParameters);
[ reducedAlphas, reducingLookupTable ] = kvlReduceAlphas( originalAlphas, compressionLookupTableFileName, sameGaussianParameters );
if ( max( abs( sum( reducedAlphas, 2 ) - 1 ) ) > 1e-5 )
    error( 'The vector of prior probabilities in the mesh nodes must always sum to one over all classes' )
end

kvlSetAlphasInMeshNodes( mesh, reducedAlphas );

priors = zeros([length(maskIndices), numberOfClasses], 'uint16');
for l = 1: numberOfClasses
    prior = kvlRasterizeAtlasMesh( mesh, imageSize, l-1 );
    priors(:,l) = prior(maskIndices);
end

meanHyperOneComponent = zeros(numberOfClasses, featureCount);
nHyperOneComponent = zeros(numberOfClasses, featureCount);
massFloor = 1e-12;
varianceFloor = 1e-6;
mixtureWeightFloor = 1e-8;
globalMean = mean(cropBufferMat, 1);
globalVariance = max(var(cropBufferMat, 1, 1), varianceFloor);

for classIndex = 1:numberOfClasses
    classMass = sum(double(priors(:,classIndex)), 1);
    if ~isfinite(classMass) || classMass <= massFloor
        meanHyperOneComponent(classIndex, :) = globalMean;
        nHyperOneComponent(classIndex, :) = globalVariance;
    else
        w = double(priors(:,classIndex)) / classMass;
        meanHyperOneComponent(classIndex, :) = w' * cropBufferMat;
        difference = cropBufferMat - meanHyperOneComponent(classIndex, :);
        weighted_var = sum((difference.^2) .* w, 1);
        nHyperOneComponent(classIndex, :) = max(weighted_var, varianceFloor);
    end
end

totalComponents = sum(numberOfComponentsPerClass);
meanHyper = zeros(totalComponents, featureCount);
nHyper = zeros(totalComponents, featureCount);
mixtureWeights = zeros(totalComponents, 1);
hyperIndex = 1;

priorsSum = sum(priors, 1);
for classIndex = 1: nClass
    if numberOfComponentsPerClass(classIndex) == 1
        meanHyper(hyperIndex, :) = meanHyperOneComponent(classIndex, :);
        nHyper(hyperIndex, :) = nHyperOneComponent(classIndex, :);
        mixtureWeights(hyperIndex, :) = 1;
        hyperIndex = hyperIndex + 1;
    else
        coreIdx = find(priors(:, classIndex)>0.001);
        coreFeatures = cropBufferMat(coreIdx, :);
        K = numberOfComponentsPerClass(classIndex);
        [clusterIdx, centroids] = kmeans(coreFeatures, K, 'Replicates', 5);
        if any(isnan(centroids(:)))
            error('kmeans find nan');
        end
        distMat = pdist2(cropBufferMat, centroids);
        [~, allClusterIdx] = min(distMat, [], 2);

        for k = 1:K
            prior = zeros(length(maskIndices), 1);
            idx = find(allClusterIdx == k);
            prior(idx) = priors(idx, classIndex);
            componentMass = sum(prior,1);
            if ~isfinite(componentMass) || componentMass <= massFloor
                meanHyper(hyperIndex, :) = centroids(k, :);
                nHyper(hyperIndex, :) = globalVariance;
                componentMass = 0;
            else
                w = double(prior/componentMass);
                meanHyper(hyperIndex, :) = w' * cropBufferMat;
                difference = cropBufferMat - meanHyper(hyperIndex,:);
                weighted_var = sum((difference.^2).*w,1);
                nHyper(hyperIndex, :) = max(weighted_var, varianceFloor);
            end

            classMass = double(priorsSum(classIndex));
            if ~isfinite(classMass) || classMass <= massFloor
                mixtureWeights(hyperIndex, :) = 1 / K;
            else
                mixtureWeights(hyperIndex, :) = max(componentMass/classMass, mixtureWeightFloor);
            end
        
            hyperIndex = hyperIndex + 1;
        end
    end
end

cropBufferOrig = cropBuffer;
if strcmp(scaleMode, 'single')
    meshSmoothingSigmas = [ 0 ]';
    imageSmoothingSigmas = [ 0 ]';
    maxItNos = [maxTotalIterations];
else
    meshSmoothingSigmas = [ 1.5 1.125 .75 0 ]';
    imageSmoothingSigmas = [ 0 0 0 0]';
    if maxTotalIterations < 4
        maxItNos = zeros(1, 4);
        maxItNos(1) = 1;
        maxItNos(4) = 1;
        if maxTotalIterations == 1
            maxItNos(1) = 0;
        elseif maxTotalIterations == 3
            maxItNos(2) = 1;
        end
    else
        baseAllocation = [7 5 5 3];
        maxItNos = floor(maxTotalIterations * baseAllocation / sum(baseAllocation));
        [~, allocationOrder] = sort((maxTotalIterations * baseAllocation / sum(baseAllocation)) - maxItNos, 'descend');
        for allocationIndex = 1:(maxTotalIterations - sum(maxItNos))
            maxItNos(allocationOrder(allocationIndex)) = maxItNos(allocationOrder(allocationIndex)) + 1;
        end
    end
end
numberOfMultiResolutionLevels = length( meshSmoothingSigmas );
positionUpdatingMaximumNumberOfIterations = deformationIterations;

for multiResolutionLevel = 1 : numberOfMultiResolutionLevels
    if maxItNos(multiResolutionLevel) == 0
        fprintf('Skipping resolution level %d (0 outer iterations)\n', multiResolutionLevel);
        continue;
    end
    kvlSetAlphasInMeshNodes( mesh, reducedAlphas )
     meshSmoothingSigma = meshSmoothingSigmas( multiResolutionLevel );
     fprintf( 'Smoothing mesh collection with kernel size %f ...', meshSmoothingSigma )
     kvlSmoothMeshCollection( meshCollection, meshSmoothingSigma )
     fprintf( 'done\n' )

    maximumNumberOfIterations = maxItNos(multiResolutionLevel);
    disp(['Resolution level: ' num2str(multiResolutionLevel) ' of ' num2str(numberOfMultiResolutionLevels)]);

    for iterationNumber = 1 : maximumNumberOfIterations
        disp(['Iteration ' num2str(iterationNumber) ' of' num2str(maximumNumberOfIterations)]);
        cropBufferMat = zeros(numel(maskIndices), featureCount);
        for i = 1:featureCount
            cropBufferMat(:,i) = cropBuffer{i}(maskIndices);
        end
        priors=zeros([length(maskIndices),numberOfClasses],'uint16');
        for l=1:numberOfClasses
            prior = kvlRasterizeAtlasMesh( mesh, imageSize(1:3), l-1 );
            priors(:,l)=prior(maskIndices);
        end
        posteriors = double( priors ) / 65535;
        priors = double(priors) / 65535;

        for EMIterationNumber = 1 : 100
            priorComponent = priors(:, componentToClassMap);
            log_priorComponent = log(priorComponent + eps);
            log_mixtureWeights = log(mixtureWeights' + eps);
            
            log_likelihood = zeros(numPoints, totalComponents);
            log_const_term = - (featureCount/2)*log(2*pi);
            
            for componentIndex = 1 : totalComponents
                mu_i = meanHyper(componentIndex, :);
                sigma2_i = nHyper(componentIndex, :);
                if any(sigma2_i <= 0)
                    error('sigma2_i found 0 or negative');
                end
                diff = cropBufferMat - repmat(mu_i, numPoints, 1);
                log_coeff = log_const_term - 0.5*sum(log(sigma2_i));
                log_exp_term = -0.5 * sum((diff.^2) ./ sigma2_i, 2);

                log_likelihood(:, componentIndex) = log_coeff + log_exp_term;
            end

            log_numerator = log_priorComponent + log_likelihood + log_mixtureWeights;
            maxLogNumerator = max(log_numerator, [], 2);
            if any(~isfinite(maxLogNumerator))
                error('maxLogNumerator is NaN or Inf');
            end
            numerator_exp = exp(log_numerator-maxLogNumerator);
            denominator = sum(numerator_exp, 2) + eps;
            q = numerator_exp ./ denominator;
            qSum = sum(q, 1);
            normalizedWeights = zeros(size(qSum));
            for classIdx = 1:max(componentToClassMap)
                idx = find(componentToClassMap == classIdx);
                classQSum = qSum(idx);
                classMass = sum(classQSum);
                if ~isfinite(classMass) || classMass <= massFloor
                    oldWeights = mixtureWeights(idx);
                    oldMass = sum(oldWeights);
                    if ~isfinite(oldMass) || oldMass <= massFloor
                        normalizedWeights(idx) = 1 / numel(idx);
                    else
                        normalizedWeights(idx) = oldWeights / oldMass;
                    end
                else
                    normalizedWeights(idx) = classQSum / classMass;
                end
                normalizedWeights(idx) = max(normalizedWeights(idx), mixtureWeightFloor);
                normalizedWeights(idx) = normalizedWeights(idx) / sum(normalizedWeights(idx));
            end

            updatedMeanHyper = zeros(totalComponents, featureCount);
            updatedNHyper = zeros(totalComponents, featureCount);
            for componentIndex = 1 : totalComponents
                qk = double(q(:,componentIndex));
                qk_sum = sum(qk, 1);
                if ~isfinite(qk_sum) || qk_sum <= massFloor
                    updatedMeanHyper(componentIndex, :) = meanHyper(componentIndex, :);
                    updatedNHyper(componentIndex, :) = nHyper(componentIndex, :);
                else
                    w = qk / qk_sum;
                    updatedMeanHyper(componentIndex, :) = w' * cropBufferMat;
                    difference = cropBufferMat - updatedMeanHyper(componentIndex, :);
                    updatedNHyper(componentIndex, :) = max(w' * (difference.^2), varianceFloor);
                end
            end

            mixtureWeights = normalizedWeights';
            meanHyper = updatedMeanHyper;
            nHyper = updatedNHyper;
        end
        if enableMeshUpdate
        if ( exist( 'optimizer', 'var') == 1 )
            try
                kvlClear( optimizer );
                kvlClear( calculator );
            catch ME
            end
        end

        haveMoved = false;

        fODFImages = [cropImage{:}];
        voxratio = dtiWeight;
        if any(~isfinite(meanHyper(:))) || any(~isfinite(nHyper(:))) || ...
                any(~isfinite(mixtureWeights(:))) || any(nHyper(:) < varianceFloor)
            error('Non-finite or invalid Gaussian-mixture parameters before mesh optimization');
        end
        calculator = kvlGetCostAndGradientCalculator('fODFGaussianMixtureToAtlasMesh', ...
            int64(0), 'Sliding', transform, 0, 0, 0, 0, fODFImages,...
            nHyper, meanHyper, mixtureWeights, numberOfComponentsPerClass, voxratio );

        [initialCost, initialGradient] = kvlEvaluateMeshPosition(calculator, mesh);
        initialGradientL2 = norm(initialGradient(:));
        initialGradientMax = max(abs(initialGradient(:)));
        fprintf('GRADIENT_DIAGNOSTIC weight=%.8g level=%d outer=%d cost=%.12g l2=%.12g maxabs=%.12g\n', ...
            dtiWeight, multiResolutionLevel, iterationNumber, initialCost, initialGradientL2, initialGradientMax);
        
        verbose=1;
        maximalDeformationStopCriterion=1e-10;
        lineSearchMaximalDeformationIntervalStopCriterion=1e-10;
        maximumNumberOfDeformationIterations=1000;
        BFGSMaximumMemoryLength=12;
        
        optimizer = kvlGetOptimizer( optimizerType, mesh, calculator, ...
            'Verbose', verbose, ...
            'MaximalDeformationStopCriterion', maximalDeformationStopCriterion, ...
            'LineSearchMaximalDeformationIntervalStopCriterion', ...
            lineSearchMaximalDeformationIntervalStopCriterion, ...
            'MaximumNumberOfIterations', maximumNumberOfDeformationIterations, ...
            'BFGS-MaximumMemoryLength', BFGSMaximumMemoryLength );   

        for positionUpdatingIterationNumber = 1 : positionUpdatingMaximumNumberOfIterations
            if THALAMUS_VERBOSE>0 || mod(positionUpdatingIterationNumber,10)==1
                disp(['Resolution level ' num2str(multiResolutionLevel) ' iteration ' num2str(iterationNumber) ' deformation iterations ' num2str(positionUpdatingIterationNumber)]);
            end
            maximalDeformation=0;

            [ minLogLikelihoodTimesPrior, maximalDeformation ] = kvlStepOptimizer( optimizer );

            if isnan(minLogLikelihoodTimesPrior)
                error('lhood is nan');
            end
            if ( maximalDeformation > 0 )
                haveMoved = true;
            end
            
            if ( maximalDeformation <= maximalDeformationStopCriterion )
                disp( 'maximalDeformation is too small; stopping' );
                break;
            end
        end        
        end
    end
end

cropBufferMat = zeros(numel(maskIndices), featureCount);
for i = 1:featureCount
    cropBufferMat(:,i) = cropBuffer{i}(maskIndices);
    kvlSetImageBuffer(cropImage{i}, cropBufferOrig{i});
end

try
    kvlClear(optimizer)
    kvlClear(calculator)
end
kvlSetAlphasInMeshNodes( mesh, originalAlphas );
numberOfClasses = size(originalAlphas, 2);

priors = kvlRasterizeAtlasMesh(mesh, imageSize);
log_posteriors = -inf([length(maskIndices), numberOfClasses]);

for classNumber = 1 : numberOfClasses
    prior = double(priors(:,:,:,classNumber));
    prior = prior(maskIndices) / 65535;
    reducedClass = reducingLookupTable(classNumber);
    hyperIndices = classToComponentMap{reducedClass};

    for hyperIdx = 1:length(hyperIndices)
        actualHyperIndex = hyperIndices(hyperIdx);
        mH = meanHyper(actualHyperIndex,:);
        nH = nHyper(actualHyperIndex,:);
        mW = mixtureWeights(actualHyperIndex);        
        
        diff = cropBufferMat - repmat(mH, numPoints, 1);
        mahal_dist_sq = sum(diff.^2 ./ repmat(nH, numPoints, 1), 2);

        log_coeff = log_const_term - 0.5*sum(log(nH));
        log_exp_term = -0.5 * mahal_dist_sq;
        log_likelihood = log_coeff + log_exp_term;

        log_prior = log(prior + eps);
        log_mW = log(mW + eps);

        log_comp = log_mW + log_likelihood + log_prior;
        if hyperIdx == 1
            log_posteriors(:, classNumber) = log_comp;
        else
            maxAB = max(log_posteriors(:,classNumber), log_comp);
            log_posteriors(:, classNumber) = maxAB + ...
                log(exp(log_posteriors(:, classNumber)-maxAB) + exp(log_comp-maxAB));
        end
    end
end

maxLogP = max(log_posteriors, [], 2);
probs = exp(log_posteriors - maxLogP);
normalizer = sum(probs, 2) + eps;
posteriors = bsxfun(@rdivide, probs, normalizer);
posteriors = uint16(round(posteriors * 65535));
kvlWriteMeshCollection( meshCollection, 'warpedMesh.txt' );

transformMatrix = double(kvlGetTransformMatrix( transform ));
inverseTransform = kvlCreateTransform( inv( transformMatrix ) );
kvlTransformMeshCollection( meshCollection, inverseTransform );
kvlWriteMeshCollection( meshCollection, 'warpedMeshNoAffine.txt' );

system([FSpath '/mri_convert asegMod.mgz asmr1.mgz -rl crop_1.mgz -rt nearest -odt float >/dev/null']);
[ asmr, tasmr ] = kvlReadCroppedImage( 'asmr1.mgz', boundingFileName );
asmrB=kvlGetImageBuffer(asmr);
kvlWriteImage( asmr, 'asmr2.mgz' );
tmp1=myMRIread('asmr1.mgz',0,tempdir);
tmp2=myMRIread('asmr2.mgz',0,tempdir);
tmp3=tmp1; tmp3.vol=tmp2.vol;
myMRIwrite(tmp3,'asmr3.mgz','float',tempdir);
[I,J,K]=ind2sub(size(tmp1.vol),find(tmp1.vol==10));
Ic1=mean(I); Jc1=mean(J); Kc1=mean(K);
[I,J,K]=ind2sub(size(tmp2.vol),find(tmp2.vol==10));
Ic2=mean(I); Jc2=mean(J); Kc2=mean(K);
shift=round([Ic2-Ic1,Jc2-Jc1,Kc2-Kc1]);
shiftNeg=-shift; shiftNeg(shiftNeg<0)=0;
shiftPos=shift; shiftPos(shiftPos<0)=0;

for i=1:numberOfClasses
    post = priors(:,:,:,i);
    post(maskIndices)=posteriors(:,i);
    
    if i==1
        L=ones(size(post));
        MAXP=post;
    else
        M=post>MAXP;
        L(M)=i;
        MAXP(M)=post(M);
    end
end
inds=L;
kk1=FreeSurferLabels(inds);
aux=zeros(size(tmp2.vol)+shiftNeg);
aux(1+shiftNeg(1):shiftNeg(1)+size(kk1,2),1+shiftNeg(2):shiftNeg(2)+size(kk1,1),1+shiftNeg(3):shiftNeg(3)+size(kk1,3))=permute(kk1,[2 1 3]);
aux=aux(1+shiftPos(1):end,1+shiftPos(2):end,1+shiftPos(3):end);
tmp3.vol=aux;
myMRIwrite(tmp3,'discreteLabels_all.mgz','float',tempdir);
tmp3.vol(tmp3.vol<8000 & tmp3.vol~=10 & tmp3.vol~=49 )=0; 

LEFT_RET=FreeSurferLabels(find( strcmp( 'Left-ThalNuc-R', cellstr( names ) ) ));
RIGHT_RET=FreeSurferLabels(find( strcmp( 'Right-ThalNuc-R', cellstr( names ) ) ));
tmp3.vol(tmp3.vol==LEFT_RET)=0;
tmp3.vol(tmp3.vol==RIGHT_RET)=0;

m1=getLargestCC(tmp3.vol<8200 & (tmp3.vol>8000 | tmp3.vol==THlabelLeft) );
m2=getLargestCC(tmp3.vol>8200 | tmp3.vol==THlabelRight)  ;
tmp3Mask =m1 | m2;
tmp3.vol(~tmp3Mask)=0;
myMRIwrite(tmp3,'discreteLabels.mgz','float',tempdir);
gtReference = [inputdir '/gt.nii.gz'];
if exist(gtReference, 'file')
    status = system([FSpath '/mri_convert discreteLabels_all.mgz ' ...
        'discreteLabels_all_1mm.mgz -rl ' gtReference ...
        ' -rt nearest -odt float > resample_all.log 2>&1']);
    if status ~= 0
        error('Segmentation all-label nearest resampling failed');
    end
    status = system([FSpath '/mri_convert discreteLabels.mgz ' ...
        'discreteLabels_1mm.mgz -rl ' gtReference ...
        ' -rt nearest -odt float > resample_thalamus.log 2>&1']);
    if status ~= 0
        error('Segmentation thalamus-label nearest resampling failed');
    end
end
