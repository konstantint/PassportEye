'''
PassportEye::MRZ: Machine-readable zone extraction and parsing.
Image processing for MRZ extraction.

Author: Konstantin Tretyakov
License: MIT
'''
import io
import os
import numpy as np
import imageio.v3 as imageio_v3
from skimage import transform, morphology, filters, measure, color
from ..util.pdf import extract_first_jpeg_in_pdf
from ..util.pipeline import Pipeline
from ..util.geometry import RotatedBox
from ..util.ocr import ocr
from .text import MRZ


class Loader(object):
    """Loads `file` to `img`.

    `file` may be:
      - a filename (str or os.PathLike) of an image or (if pdf_aware) of a PDF with an embedded JPEG,
      - the contents of an image file: bytes, bytearray, memoryview, a binary stream, or a 1-D (or Nx1) uint8 numpy array,
        such as the one returned by OpenCV's cv2.imencode,
      - an image itself: a numpy array (HxW grayscale, HxWx3 RGB or HxWx4 RGBA, e.g. a frame from OpenCV's VideoCapture.read,
        which is BGR rather than RGB, see README) or anything numpy can convert to one, such as a PIL Image.
    """

    __depends__ = []
    __provides__ = ['img']

    def __init__(self, file, as_gray=True, pdf_aware=True):
        self.file = file
        self.as_gray = as_gray
        self.pdf_aware = pdf_aware

    def _imread(self, file):
        """Reads an image from a filename, bytes or a binary stream.

        This used to be skimage.io.imread(..., plugin='imageio') with a fallback to plugin='matplotlib'.
        The plugin infrastructure of skimage.io is deprecated since 0.25 and is removed in 0.27,
        so we call the libraries those plugins wrapped directly, keeping the same behaviour."""
        img = self._postprocess(imageio_v3.imread(file))
        if img is not None and len(img.shape) != 2:
            # The PIL plugin somewhy fails to load some images
            import matplotlib.image  # pylint: disable=import-outside-toplevel
            img = self._postprocess(matplotlib.image.imread(file))
        return img

    def _postprocess(self, img):
        """Mirrors what skimage.io.imread does after reading: writable array, channels last, optional conversion to gray."""
        img = np.asarray(img)
        if not img.flags['WRITEABLE']:
            img = img.copy()
        if img.ndim > 2:
            if img.shape[-1] not in (3, 4) and img.shape[-3] in (3, 4):
                img = np.swapaxes(img, -1, -3)
                img = np.swapaxes(img, -2, -3)
            if self.as_gray:
                if img.shape[2] == 4:
                    img = color.rgba2rgb(img)
                img = color.rgb2gray(img)
        return img

    def __call__(self):
        file = self.file
        if isinstance(file, os.PathLike):
            file = os.fspath(file)
        if isinstance(file, str):
            if self.pdf_aware and file.lower().endswith('.pdf'):
                with open(file, 'rb') as f:
                    img_data = extract_first_jpeg_in_pdf(f)
                if img_data is None:
                    return None
                return self._imread(img_data)
            else:
                return self._imread(file)
        elif isinstance(file, io.TextIOBase):
            raise TypeError("The file was opened in text mode, open it in binary mode instead: open(filename, 'rb')")
        elif isinstance(file, (bytes, io.IOBase)):
            return self._imread(file)
        elif isinstance(file, (bytearray, memoryview)):
            return self._imread(bytes(file))
        elif isinstance(file, np.ndarray) and file.dtype == np.uint8 and (file.ndim == 1 or (file.ndim == 2 and file.shape[1] == 1)):
            # Encoded image file contents, e.g. the output of cv2.imencode (which has shape Nx1)
            return self._imread(file.tobytes())
        elif isinstance(file, np.ndarray) or hasattr(file, '__array_interface__') or hasattr(file, '__array__'):
            # An image as a pixel array (Issue #38). Copy it, so that the caller's array is never modified or aliased.
            img = np.array(file)
            if img.ndim not in (2, 3):
                raise ValueError("Expected a 2D (grayscale) or 3D (color) image array, got shape %s" % (img.shape,))
            return self._postprocess(img)
        raise TypeError("Unsupported input type %s: expected a filename, bytes, a binary stream or an image array" % type(file).__name__)


class Scaler(object):
    """Scales `image` down to `img_scaled` so that its width is at most 250."""

    __depends__ = ['img']
    __provides__ = ['img_small', 'scale_factor']

    def __init__(self, max_width=250):
        self.max_width = max_width

    def __call__(self, img):
        scale_factor = self.max_width / float(img.shape[1])
        if scale_factor <= 1:
            img_small = transform.rescale(img, scale_factor, mode='constant', channel_axis=None, anti_aliasing=True)
        else:
            scale_factor = 1.0
            img_small = img
        return img_small, scale_factor


def _square_footprint(size):
    """Returns a `size` x `size` morphological footprint.

    scikit-image 0.25 introduced `footprint_rectangle` and deprecated
    `square`/`rectangle` in favor of it; the old functions are scheduled
    for removal in 0.27. This keeps us working across the full range of
    scikit-image versions this package supports (>= 0.19.0) both before
    and after that removal.
    """
    if hasattr(morphology, 'footprint_rectangle'):
        return morphology.footprint_rectangle((size, size))
    return morphology.square(size)


class BooneTransform(object):
    """Processes `img_small` according to Hans Boone's method
    (http://www.pyimagesearch.com/2015/11/30/detecting-machine-readable-zones-in-passport-images/)
    Outputs a `img_binary` - a result of threshold_otsu(closing(sobel(black_tophat(img_small)))

    :param border_clear: when positive, this fraction of the image width is set to zero on the left and right side of
        `img_binary` (as in the original method). This disconnects the MRZ from the edges of a card or from a patterned
        background touching it (Issue #63). It is not done by default (see TryClearBorder), as it would cut off
        the ends of an MRZ which spans the whole width of the image."""

    __depends__ = ['img_small']
    __provides__ = ['img_binary']

    def __init__(self, square_size=5, border_clear=0.0):
        self.square_size = square_size
        self.border_clear = border_clear

    def __call__(self, img_small):
        m = _square_footprint(self.square_size)
        img_th = morphology.black_tophat(img_small, m)
        img_sob = abs(filters.sobel_v(img_th))
        img_closed = morphology.closing(img_sob, m)
        threshold = filters.threshold_otsu(img_closed)
        img_binary = img_closed > threshold
        border = int(round(img_binary.shape[1] * self.border_clear))
        if border > 0:
            img_binary[:, :border] = False
            img_binary[:, -border:] = False
        return img_binary


class MRZBoxLocator(object):
    """Extracts putative MRZs as RotatedBox instances from the contours of `img_binary`"""

    __depends__ = ['img_binary']
    __provides__ = ['boxes']

    def __init__(self, max_boxes=4, min_points_in_contour=50, min_area=500, min_box_aspect=5, angle_tol=0.1,
                 lineskip_tol=1.5, box_type='bb'):
        self.max_boxes = max_boxes
        self.min_points_in_contour = min_points_in_contour
        self.min_area = min_area
        self.min_box_aspect = min_box_aspect
        self.angle_tol = angle_tol
        self.lineskip_tol = lineskip_tol
        self.box_type = box_type

    def __call__(self, img_binary):
        cs = measure.find_contours(img_binary, 0.5)

        # Collect contours into RotatedBoxes
        results = []
        for c in cs:
            # Now examine the bounding box. If it is too small, we ignore the contour
            ll, ur = np.min(c, 0), np.max(c, 0)
            wh = ur - ll
            if wh[0] * wh[1] < self.min_area:
                continue

            # Finally, construct the rotatedbox. If its aspect ratio is too small, we ignore it
            rb = RotatedBox.from_points(c, self.box_type)
            if rb.height == 0 or rb.width / rb.height < self.min_box_aspect:
                continue

            # All tests fine, add to the list
            results.append(rb)

        # Next sort and leave only max_boxes largest boxes by area
        results.sort(key=lambda x: -x.area)
        return self._fixup_boxes(self._merge_boxes(results[0:self.max_boxes]))

    def _are_aligned_angles(self, b1, b2):
        "Are two boxes aligned according to their angle?"
        return abs(b1 - b2) <= self.angle_tol or abs(np.pi - abs(b1 - b2)) <= self.angle_tol

    def _are_nearby_parallel_boxes(self, b1, b2):
        "Are two boxes nearby, parallel, and similar in width?"
        if not self._are_aligned_angles(b1.angle, b2.angle):
            return False
        # Otherwise pick the smaller angle and see whether the two boxes are close according to the "up" direction wrt that angle
        angle = min(b1.angle, b2.angle)
        return abs(np.dot(b1.center - b2.center, [-np.sin(angle), np.cos(angle)])) < self.lineskip_tol * (
            b1.height + b2.height) and (b1.width > 0) and (b2.width > 0) and (0.5 < b1.width / b2.width < 2.0)

    def _merge_any_two_boxes(self, box_list):
        """Given a list of boxes, finds two nearby parallel ones and merges them. Returns false if none found."""
        n = len(box_list)
        for i in range(n):
            for j in range(i + 1, n):
                if self._are_nearby_parallel_boxes(box_list[i], box_list[j]):
                    # Remove the two boxes from the list, add a new one
                    a, b = box_list[i], box_list[j]
                    merged_points = np.vstack([a.points, b.points])
                    merged_box = RotatedBox.from_points(merged_points, self.box_type)
                    if merged_box.width / merged_box.height >= self.min_box_aspect:
                        box_list.remove(a)
                        box_list.remove(b)
                        box_list.append(merged_box)
                        return True
        return False

    def _merge_boxes(self, box_list):
        """Mergest nearby parallel boxes in the given list."""
        while self._merge_any_two_boxes(box_list):
            pass
        return box_list

    def _fixup_boxes(self, box_list):
        """If the box's angle is np.pi/2 +- 0.01, we shall round it to np.pi/2.

        This way image extraction is fast and introduces no distortions.
        and this may be more important than being perfectly straight
        similar for 0 angle.
        The box_list is fixed in-place (but also returned).
        """
        for box in box_list:
            if abs(abs(box.angle) - np.pi / 2) <= 0.01:
                box.angle = np.pi / 2
            if abs(box.angle) <= 0.01:
                box.angle = 0.0
        return box_list

class ExtractAllBoxes(object):
    """Extract all the images from the boxes, for external OCR processing"""

    __provides__ = ['rois']
    __depends__ = ['boxes', 'img', 'scale_factor']

    def __call__(self, boxes, img, scale_factor):
        return [box.extract_from_image(img, 1.0 / scale_factor) for box in boxes]


class FindFirstValidMRZ(object):
    """Iterates over boxes found by MRZBoxLocator, passes them to BoxToMRZ, finds the first valid MRZ
    or the best-scoring MRZ"""

    __provides__ = ['box_idx', 'roi', 'text', 'mrz']
    __depends__ = ['boxes', 'img', 'img_small', 'scale_factor', '__data__']

    def __init__(self, use_original_image=True, extra_cmdline_params=''):
        self.box_to_mrz = BoxToMRZ(use_original_image, extra_cmdline_params=extra_cmdline_params)

    def __call__(self, boxes, img, img_small, scale_factor, data):
        mrzs = []
        data['__debug__mrz'] = []
        for i, b in enumerate(boxes):
            roi, text, mrz = self.box_to_mrz(b, img, img_small, scale_factor)
            data['__debug__mrz'].append((roi, text, mrz))
            if mrz.valid:
                return i, roi, text, mrz
            elif mrz.valid_score > 0:
                mrzs.append((i, roi, text, mrz))
        if not mrzs:
            return None, None, None, None
        else:
            mrzs.sort(key=lambda x: x[3].valid_score)
            return mrzs[-1]


class BoxToMRZ(object):
    """Extracts ROI from the image, corresponding to a box found by MRZBoxLocator, does OCR and MRZ parsing on this region."""

    __provides__ = ['roi', 'text', 'mrz']
    __depends__ = ['box', 'img', 'img_small', 'scale_factor']

    def __init__(self, use_original_image=True, extra_cmdline_params=''):
        """
        :param use_original_image: when True, the ROI is extracted from img, otherwise from img_small
        """
        self.use_original_image = use_original_image
        self.extra_cmdline_params = extra_cmdline_params

    def __call__(self, box, img, img_small, scale_factor):
        img = img if self.use_original_image else img_small
        scale = 1.0 / scale_factor if self.use_original_image else 1.0
        roi = box.extract_from_image(img, scale)
        text = ocr(roi, extra_cmdline_params=self.extra_cmdline_params)

        if '>>' in text or ('>' in text and '<' not in text):
            # Most probably we need to reverse the ROI
            roi = roi[::-1, ::-1]
            text = ocr(roi, extra_cmdline_params=self.extra_cmdline_params)

        if '<' not in text:
            # Assume this is unrecoverable and stop here (TODO: this may be premature, although it saves time on useless stuff)
            mrz = MRZ.from_ocr(text)
            mrz.aux['method'] = 'direct'  # Issue #55: this MRZ may still be returned as the best one, so it needs a method too
            return roi, text, mrz

        mrz = MRZ.from_ocr(text)
        mrz.aux['method'] = 'direct'

        # Now try improving the result via hacks
        if not mrz.valid:
            text, mrz = self._try_larger_image(roi, text, mrz)

        # Sometimes the filter used for enlargement is important!
        if not mrz.valid:
            text, mrz = self._try_larger_image(roi, text, mrz, 1)

        if not mrz.valid:
            text, mrz = self._try_black_tophat(roi, text, mrz)

        if not mrz.valid:
            text, mrz = self._try_thicken(roi, text, mrz)

        return roi, text, mrz

    def _try_thicken(self, roi, cur_text, cur_mrz, char_height=36):
        """Attempts to improve the OCR result for MRZs printed with a thin font (Issue #65), whose strokes get broken
        when the image is binarized at its original size, by scaling the image up, binarizing it with a local
        threshold and thickening the strokes. The variants are judged by the check digits."""
        # An MRZ has 2 or 3 lines, spaced about 1.5-2 character heights apart: estimate the scale from the roi height
        n_lines = 3 if roi.shape[1] < roi.shape[0] * 7 else 2
        scale_by = char_height / (roi.shape[0] / (n_lines * 1.8))
        if scale_by > 1.2:
            roi = transform.rescale(roi, min(scale_by, 6.0), order=3, mode='edge', channel_axis=None, anti_aliasing=False)
        window_size = 2 * int(char_height * 1.5) + 1
        roi_bw = (roi > filters.threshold_sauvola(roi, window_size=window_size)).astype(np.uint8) * 255
        for thicken_by in [0, 3, 5]:
            # Eroding the white background makes the dark strokes thicker
            roi_v = roi_bw if thicken_by == 0 else morphology.erosion(roi_bw, _square_footprint(thicken_by))
            new_text = ocr(roi_v, extra_cmdline_params=self.extra_cmdline_params)
            new_mrz = MRZ.from_ocr(new_text)
            if new_mrz.valid_score > cur_mrz.valid_score:
                new_mrz.aux['method'] = 'thicken(%d)' % thicken_by
                cur_text, cur_mrz = new_text, new_mrz
                if cur_mrz.valid:
                    break
        return cur_text, cur_mrz

    def _try_larger_image(self, roi, cur_text, cur_mrz, filter_order=3):
        """Attempts to improve the OCR result by scaling the image. If the new mrz is better, returns it, otherwise returns
        the old mrz."""
        if roi.shape[1] <= 700:
            scale_by = int(1050.0 / roi.shape[1] + 0.5)
            roi_lg = transform.rescale(roi, scale_by, order=filter_order, mode='constant', channel_axis=None,
                                       anti_aliasing=True)
            new_text = ocr(roi_lg, extra_cmdline_params=self.extra_cmdline_params)
            new_mrz = MRZ.from_ocr(new_text)
            new_mrz.aux['method'] = 'rescaled(%d)' % filter_order
            if new_mrz.valid_score > cur_mrz.valid_score:
                cur_mrz = new_mrz
                cur_text = new_text
        return cur_text, cur_mrz

    def _try_black_tophat(self, roi, cur_text, cur_mrz):
        roi_b = morphology.black_tophat(roi, morphology.disk(5))
        # There are some examples where this line basically hangs for an undetermined amount of time.
        new_text = ocr(roi_b, extra_cmdline_params=self.extra_cmdline_params)
        new_mrz = MRZ.from_ocr(new_text)
        if new_mrz.valid_score > cur_mrz.valid_score:
            new_mrz.aux['method'] = 'black_tophat'
            cur_text, cur_mrz = new_text, new_mrz

        new_text, new_mrz = self._try_larger_image(roi_b, cur_text, cur_mrz)
        if new_mrz.valid_score > cur_mrz.valid_score:
            new_mrz.aux['method'] = 'black_tophat(rescaled(3))'
            cur_text, cur_mrz = new_text, new_mrz

        return cur_text, cur_mrz


def _score(mrz):
    return -1 if mrz is None else mrz.valid_score


def _same_boxes(boxes1, boxes2):
    if boxes1 is None or boxes2 is None or len(boxes1) != len(boxes2):
        return False
    return all(np.allclose([a.center[0], a.center[1], a.width, a.height, a.angle],
                           [b.center[0], b.center[1], b.width, b.height, b.angle]) for a, b in zip(boxes1, boxes2))


def _rerun_with_component(pipeline, name, component, mrz, method_suffix, skip_if_same_boxes=False):
    """Replaces the pipeline component `name` with `component` and recomputes the MRZ.
    If the new MRZ is better than `mrz`, returns it, otherwise restores the previous state of the pipeline and returns `mrz`."""
    saved = {k: v for k, v in pipeline.data.items() if k not in ('__data__', '__pipeline__')}
    old_component = pipeline.components[name]
    pipeline.replace_component(name, component)
    new_mrz = None
    if not (skip_if_same_boxes and _same_boxes(pipeline['boxes'], saved.get('boxes'))):
        new_mrz = pipeline['mrz']
    if _score(new_mrz) > _score(mrz):
        new_mrz.aux['method'] = new_mrz.aux.get('method', '') + method_suffix
        return new_mrz
    pipeline.replace_component(name, old_component)
    pipeline.data.update(saved)
    return mrz


class TryOtherMaxWidth(object):
    """
    If no valid mrz was found so far in the current pipeline,
    changes the max_width parameter of the scaler to 1000 and reruns the pipeline again.
    """

    __provides__ = ['mrz_final']
    __depends__ = ['mrz', '__pipeline__']

    def __init__(self, other_max_width=1000):
        self.other_max_width = other_max_width

    def __call__(self, mrz, __pipeline__):
        if mrz is not None and mrz.valid:
            return mrz
        # We'll only try this if we see that img_binary.mean() is very small or img.mean() is very large (i.e. image is mostly white).
        if not (__pipeline__['img_binary'].mean() < 0.01 or __pipeline__['img'].mean() > 0.95):
            return mrz
        method_suffix = '|max_width(%d)' % self.other_max_width
        if mrz is None:
            # Nothing to lose: keep whatever is found
            __pipeline__.replace_component('scaler', Scaler(self.other_max_width))
            new_mrz = __pipeline__['mrz']
            if new_mrz is not None:
                new_mrz.aux['method'] = new_mrz.aux.get('method', '') + method_suffix
            return new_mrz
        # An invalid MRZ was found (e.g. by one of the fallbacks in BoxToMRZ): only replace it by a better one
        return _rerun_with_component(__pipeline__, 'scaler', Scaler(self.other_max_width), mrz, method_suffix)


class TryClearBorder(object):
    """
    If no valid MRZ was found so far, clears a band of `border_clear` * width on the left and right of `img_binary`
    and reruns the pipeline (Issue #63).

    This helps when the MRZ is so close to the edge of a card (or to a patterned background) at the left or right
    side of the image that they merge into a single region in `img_binary`, which is then rejected for not looking
    like an MRZ. It does not help when the document lies in the middle of a patterned background.
    The new result is only used if it is better, otherwise the state of the pipeline is restored.
    """

    __provides__ = ['mrz_final']
    __depends__ = ['mrz_max_width', '__pipeline__']

    def __init__(self, border_clear=0.05):
        self.border_clear = border_clear

    def __call__(self, mrz, __pipeline__):
        if mrz is not None and mrz.valid:
            return mrz
        square_size = getattr(__pipeline__.components['boone'], 'square_size', 5)
        # If clearing the border does not change the boxes, rerunning the OCR is pointless
        return _rerun_with_component(__pipeline__, 'boone', BooneTransform(square_size, self.border_clear), mrz,
                                     '|border_clear(%g)' % self.border_clear, skip_if_same_boxes=True)


class MRZPipeline(Pipeline):
    """This is the "currently best-performing" pipeline for parsing MRZ from a given image file."""

    def __init__(self, file, extra_cmdline_params=''):
        super(MRZPipeline, self).__init__()
        self.version = '1.0'  # In principle we might have different pipelines in use, so possible backward compatibility is an issue
        self.file = file
        self.add_component('loader', Loader(file))
        self.add_component('scaler', Scaler())
        self.add_component('boone', BooneTransform())
        self.add_component('box_locator', MRZBoxLocator())
        self.add_component('mrz', FindFirstValidMRZ(extra_cmdline_params=extra_cmdline_params))
        self.add_component('other_max_width', TryOtherMaxWidth(), provides=['mrz_max_width'])
        self.add_component('clear_border', TryClearBorder())

        # Step used by extract_mrz_rois (not even invoked by the standard result method)
        self.add_component('extractor', ExtractAllBoxes())

    @property
    def result(self):
        if self['img'] is None:  # E.g. a PDF without an embedded JPEG
            return None
        return self['mrz_final']


def read_mrz(file, save_roi=False, extra_cmdline_params=''):
    """The main interface function to this module, encapsulating the recognition pipeline.
       Given an image filename, runs MRZPipeline on it, returning the parsed MRZ object.

    :param file: A filename, file contents (bytes or a binary stream), or the image itself as a numpy array
                 (e.g. a frame from OpenCV, see README), or a PIL Image. See Loader for details.
    :param save_roi: when this is True, the .aux['roi'] field will contain the Region of Interest where the MRZ was parsed from.
    :param extra_cmdline_params:extra parameters to the ocr.py
    """
    p = MRZPipeline(file, extra_cmdline_params)
    mrz = p.result
    if mrz is not None and save_roi:
        mrz.aux['roi'] = p['roi']
    return mrz
