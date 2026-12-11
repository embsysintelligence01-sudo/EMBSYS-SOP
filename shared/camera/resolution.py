"""Source dimensions and calibration coordinates for the purity camera."""
import numpy as np

RESOLUTIONS = {
    '2560x1440': (2560, 1440),
    '1920x1080': (1920, 1080),
    '1280x720': (1280, 720),
}
REFERENCE_SIZE = RESOLUTIONS['2560x1440']


def pixel_scale(shape):
    """Preserve physical distances when using the same bench field of view."""
    size = (shape[1], shape[0])
    return size[0] / REFERENCE_SIZE[0] if size in RESOLUTIONS.values() else 1.


def project_points(points, source, target):
    """Map pixel positions between images using their matching edge pixels."""
    if points is None:
        return None
    xy = np.asarray(points)
    ratio = (np.asarray(target, float)-1)/(np.asarray(source, float)-1)
    return np.rint(xy*ratio).astype(np.int32)
