'''
Test module for use with py.test.
Read more here: http://pytest.org/
'''
from unittest import mock
from passporteye.mrz import image as image_module
from passporteye.mrz.image import _square_footprint


def test_square_footprint_shape():
    """Regardless of which scikit-image code path is taken, the footprint
    must be a `size` x `size` array of ones, matching what BooneTransform
    expects from morphology.square()/morphology.footprint_rectangle()."""
    fp = _square_footprint(5)
    assert fp.shape == (5, 5)
    assert (fp == 1).all()


def test_square_footprint_prefers_footprint_rectangle_when_available():
    """scikit-image >= 0.25 exposes footprint_rectangle and deprecates
    square() (removal scheduled for 0.27), so it must be preferred
    whenever available."""
    fake_morphology = mock.Mock(spec=['footprint_rectangle', 'square'])
    fake_morphology.footprint_rectangle.return_value = 'fp_result'
    with mock.patch.object(image_module, 'morphology', fake_morphology):
        result = _square_footprint(5)
    fake_morphology.footprint_rectangle.assert_called_once_with((5, 5))
    fake_morphology.square.assert_not_called()
    assert result == 'fp_result'


def test_square_footprint_falls_back_on_old_skimage():
    """scikit-image < 0.25 has no footprint_rectangle at all, so this must
    fall back to square() to keep supporting the package's stated floor
    of scikit-image >= 0.19.0."""
    fake_morphology = mock.Mock(spec=['square'])  # no footprint_rectangle attr
    fake_morphology.square.return_value = 'square_result'
    with mock.patch.object(image_module, 'morphology', fake_morphology):
        result = _square_footprint(5)
    fake_morphology.square.assert_called_once_with(5)
    assert result == 'square_result'


def test_boone_border_clear():
    import numpy as np
    from passporteye.mrz.image import BooneTransform
    img = np.random.RandomState(0).rand(100, 200)
    assert BooneTransform()(img)[:, :6].any()
    img_binary = BooneTransform(border_clear=0.05)(img)
    assert not img_binary[:, :10].any() and not img_binary[:, -10:].any()
    assert img_binary[:, 10:-10].any()


def _clear_border_pipeline(mrz_if_cleared):
    """A pipeline with the structure of MRZPipeline, where the "OCR" only succeeds if the border of img_binary is clear."""
    import numpy as np
    from passporteye.mrz.image import BooneTransform, TryClearBorder
    from passporteye.mrz.text import MRZ
    from passporteye.util.pipeline import Pipeline

    def find_mrz(img_binary, boxes):
        if mrz_if_cleared and not img_binary[:, :10].any():
            mrz = MRZ.from_ocr('IDAUT10000999<6<<<<<<<<<<<<<<<\n7109094F1112315AUT<<<<<<<<<<<6\nMUSTERFRAU<<ISOLDE<<<<<<<<<<<<')
            mrz.aux['method'] = 'direct'
            return mrz
        return None

    p = Pipeline()
    p.add_component('scaler', lambda: np.random.RandomState(0).rand(100, 200), provides=['img_small'], depends=[])
    p.add_component('boone', BooneTransform())
    p.add_component('box_locator', lambda img_binary: [], provides=['boxes'], depends=['img_binary'])
    p.add_component('mrz', find_mrz, provides=['mrz'], depends=['img_binary', 'boxes'])
    p.add_component('other_max_width', lambda mrz: mrz, provides=['mrz_max_width'], depends=['mrz'])
    p.add_component('clear_border', TryClearBorder())
    return p


def test_issue63_clear_border_fallback(monkeypatch):
    from passporteye.mrz import image
    # Pretend that clearing the border has changed the boxes, so that the "OCR" is rerun
    monkeypatch.setattr(image, '_same_boxes', lambda a, b: False)
    p = _clear_border_pipeline(mrz_if_cleared=True)
    mrz = p['mrz_final']
    assert mrz.valid_score > 0
    assert mrz.aux['method'] == 'direct|border_clear(0.05)'
    assert not p['img_binary'][:, :6].any()  # The pipeline state corresponds to the returned result


def test_issue63_clear_border_restores_state(monkeypatch):
    from passporteye.mrz import image
    monkeypatch.setattr(image, '_same_boxes', lambda a, b: False)
    p = _clear_border_pipeline(mrz_if_cleared=False)
    boone, img_binary = p.components['boone'], p['img_binary']
    assert p['mrz_final'] is None
    assert p.components['boone'] is boone
    assert p['img_binary'] is img_binary  # Restored, not recomputed


def _max_width_pipeline(score_by_width):
    """A pipeline with the structure of MRZPipeline on a mostly white image,
    where the "OCR" result depends on the width of img_small."""
    import numpy as np
    from passporteye.mrz.image import Scaler, TryOtherMaxWidth
    from passporteye.mrz.text import MRZ
    from passporteye.util.pipeline import Pipeline

    def find_mrz(img_small):
        mrz = MRZ.from_ocr('IDAUT10000999<6<<<<<<<<<<<<<<<\n7109094F1112315AUT<<<<<<<<<<<6\nMUSTERFRAU<<ISOLDE<<<<<<<<<<<<')
        mrz.valid_score = score_by_width[img_small.shape[1]]
        mrz.valid = False
        mrz.aux['method'] = 'thicken(0)'
        return mrz

    p = Pipeline()
    p.add_component('loader', lambda: np.ones((100, 2000)), provides=['img'], depends=[])
    p.add_component('scaler', Scaler())
    p.add_component('boone', lambda img_small: np.zeros_like(img_small, dtype=bool), provides=['img_binary'], depends=['img_small'])
    p.add_component('mrz', find_mrz, provides=['mrz'], depends=['img_small'])
    p.add_component('other_max_width', TryOtherMaxWidth())
    return p


def test_other_max_width_after_invalid_mrz():
    # A weak (invalid) MRZ found at the default width must not prevent trying the larger width, which used to
    # only be tried when no MRZ was found at all. The better result is used.
    p = _max_width_pipeline({250: 2, 1000: 98})
    mrz = p['mrz_final']
    assert mrz.valid_score == 98
    assert mrz.aux['method'] == 'thicken(0)|max_width(1000)'
    assert p['img_small'].shape[1] == 1000


def test_other_max_width_keeps_better_result():
    p = _max_width_pipeline({250: 94, 1000: 50})
    img_small = p['img_small']
    mrz = p['mrz_final']
    assert mrz.valid_score == 94
    assert mrz.aux['method'] == 'thicken(0)'
    assert p['img_small'] is img_small  # The pipeline state is restored
