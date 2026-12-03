# Copyright 2024 - Andrew Kwok Fai LUI, 
# Robotics and Autonomous Systems Group, REF, RI
# and the Queensland University of Technology

__author__ = 'Andrew Lui'
__copyright__ = 'Copyright 2024'
__license__ = 'GPL'
__version__ = '1.0'
__email__ = 'ak.lui@qut.edu.au'
__status__ = 'Development'

import os
from unittest.mock import patch

import numpy as np
import yaml
from detector.models import DetectorExceptionCodes, DetectorFailed
from detector.models import reconstruct
from detector.models.reconstruct import ImageReconstructModel, ImageReconstructModelHelper
from detector.models.models_config import ModelsConfigNames
from detector.models.imaging_tools import ImageFileTools

def test_detector_fallback_order():
    image = np.random.default_rng(42).integers(0, 256, (320, 600, 3), dtype=np.uint8)
    images = [image[:, :400].copy(), image[:, 200:].copy()]
    config_file = os.path.join(os.path.dirname(__file__), '../../../../config/system_config.yaml')
    with open(config_file) as infile:
        configured_params = yaml.safe_load(infile)['cgras_detector']
    make_detector = reconstruct._make_feature_detector

    def fail_until_kaze(detector, **settings):
        if detector != 'kaze':
            raise DetectorFailed(DetectorExceptionCodes.RECO_MATCH_FAILED, 'Forced matching failure')
        return make_detector(detector, **settings)

    for params in ({}, configured_params):
        with patch.object(reconstruct, '_make_feature_detector', side_effect=fail_until_kaze) as factory:
            model = reconstruct.ImageReconstruct1DModel(images, row_index=0, **params)
        assert [call.kwargs['detector'] for call in factory.call_args_list] == ['sift', 'brisk', 'kaze']
        assert len(model.get_camera_transforms_row()) == len(images)

def test_kaze_parameters_and_initialization_error():
    with patch.object(reconstruct.cv2, 'KAZE_create', wraps=reconstruct.cv2.KAZE_create) as factory:
        reconstruct._make_feature_detector('kaze', threshold=0.0005)
    factory.assert_called_once_with(threshold=0.0005)
    with patch.object(reconstruct.cv2, 'KAZE_create', side_effect=reconstruct.cv2.error('Forced failure')):
        try:
            reconstruct._make_feature_detector('kaze')
        except DetectorFailed as error:
            assert 'Unable to initialize the OpenCV KAZE feature detector' in str(error)
        else:
            raise AssertionError('KAZE initialization failure must be reported')

def test_successful_sift_does_not_try_fallbacks():
    image = np.random.default_rng(42).integers(0, 256, (320, 600, 3), dtype=np.uint8)
    images = [image[:, :400].copy(), image[:, 200:].copy()]
    with patch.object(reconstruct, '_make_feature_detector', wraps=reconstruct._make_feature_detector) as factory:
        reconstruct.ImageReconstruct1DModel(images, row_index=0)
    assert [call.kwargs['detector'] for call in factory.call_args_list] == ['sift']

def test_ambiguous_matches_retry_stricter_filter_before_relaxing_confidence():
    image = np.random.default_rng(42).integers(0, 256, (320, 800, 3), dtype=np.uint8)
    images = [image[:, start:start + 400].copy() for start in (0, 200, 400)]
    matcher_class = reconstruct.FeatureMatcher

    def make_matcher(**kwargs):
        matcher = matcher_class(**kwargs)
        if kwargs['match_conf'] == 0.2:
            match_features = matcher.match_features

            def ambiguous_matches(features):
                matches = match_features(features)
                for match in matches:
                    match.confidence = 0
                return matches

            matcher.match_features = ambiguous_matches
        return matcher

    with patch.object(reconstruct, 'FeatureMatcher', side_effect=make_matcher) as factory:
        model = reconstruct.ImageReconstruct1DModel(
            images, row_index=0, reco_feature_detectors=['sift'],
            reco_feature_matcher_match_conf=0.2,
            reco_image_matching_min_confidence=0.1,
        )
    assert [call.kwargs['match_conf'] for call in factory.call_args_list] == [0.2, 0.35]
    assert model.get_confidence_matrix()[0, 1] >= 0.1
    assert len(model.get_camera_transforms_row()) == len(images)

def test_overlap_retry_rejects_missing_overlap_features():
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    detector = reconstruct._make_feature_detector('sift')
    features = [detector.detect_features(image) for _ in range(2)]
    matcher = reconstruct.FeatureMatcher(matcher_type='affine', match_conf=0.35)
    try:
        reconstruct._match_adjacent_overlap_features([image, image], features, detector, matcher)
    except DetectorFailed as error:
        assert 'Insufficient features in the overlap' in str(error)
    else:
        raise AssertionError('Blank overlap must not produce a successful registration')

def sample_reconstruct_params():
    logdata_folder = '/home/qcr/cgras_data/test/detector'
    params = {
        'logdata_folder': logdata_folder, 
        ModelsConfigNames.RECO_MODEL_FILENAME.value: 'reco_model.yaml',
        ModelsConfigNames.RECO_DEGUG_IMAGE_ORIGINAL_SCALE.value: False,
        ModelsConfigNames.RECO_DEBUG_FEATURE_MATCH_IMAGES.value: True,
        ModelsConfigNames.RECO_FEATURE_DETECTORS.value: 'brisk',
        ModelsConfigNames.RECO_FEATURE_MATCHING_CONFIDENCE_THRESHOLD.value: 1.0,
        ModelsConfigNames.RECO_IMAGE_MATCHING_MIN_CONFIDENCE.value: 1.0,
        ModelsConfigNames.RECO_IMAGE2D_MATCHING_MIN_CONFIDENCE.value: 1.0,
        ModelsConfigNames.RECO_WORKING_SCALE.value: 0.1, 
    } 
    return params

def sample_tile_sample_filepath():
    filepath = os.path.join(os.path.dirname(__file__), '../../../../docs/detector_tile_sample_import_chris_mis5_t01_241119.yaml')
    return filepath

def test_build_reco_model():
    # load images_2d_list
    tile_sample_yaml_filepath = sample_tile_sample_filepath()
    images_2d_list = ImageFileTools.tile_sample_file_to_image_2d_list(tile_sample_yaml_filepath)
    image_grid_dimension = (len(images_2d_list[0]), len(images_2d_list), )
    print(f'images_2d_list dimension: {image_grid_dimension}')
    # load params for reco_model
    params = sample_reconstruct_params()

    reco_model = ImageReconstructModel(images_2d_list=images_2d_list, **params)
    reco_model.build()
    
    # test image grid size
    assert reco_model.get_image_map_size() == image_grid_dimension
    # test reconstructed image size
    reco_model.get_whole_reco_image_size() == (2549, 2514,)
    
    # save the reco_model to a file
    reco_model_filepath = os.path.join(params['logdata_folder'], params[ModelsConfigNames.RECO_MODEL_FILENAME.value])
    ImageReconstructModelHelper.to_yaml(reco_model, reco_model_filepath)
    
    assert os.path.isfile(reco_model_filepath)
    
def test_load_reco_model():
    # load params for reco_model
    params = sample_reconstruct_params()  
    # compute filepath
    reco_model_filepath = os.path.join(params['logdata_folder'], params[ModelsConfigNames.RECO_MODEL_FILENAME.value])     
    reco_model:ImageReconstructModel = ImageReconstructModelHelper.from_yaml_file(reco_model_filepath)
    reco_model.print_info()    
    return reco_model

def interactive_test():
    reco_model = test_load_reco_model()
    while True:
        col_index = int(input('Enter image column index: '))
        row_index = int(input('Enter image row index: '))    
        x = int(input('Enter x: '))
        y = int(input('Enter y: '))               
        result = reco_model.map_locations(col_index, row_index, (x, y))
        print(f'Point ({x, y}) is mapped to ({result})')

if __name__ == '__main__':
    test_build_reco_model()
    # test_load_reco_model()