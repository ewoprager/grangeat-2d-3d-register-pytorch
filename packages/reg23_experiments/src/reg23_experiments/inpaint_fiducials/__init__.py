"""
Command-line tool that removes high-attenuation fiducial markers (e.g. steel ball bearings) by inpainting, and saves
the result as a new image:

- from a CT (spherical markers, in 3D; see `reg23_experiments.ops.inpaint`), or
- from a 2D X-ray (circular projections of the markers; see `reg23_experiments.ops.inpaint_xray`).

Usage (from the repository root, so that `logging.conf` is found):

    uv run -m reg23_experiments.inpaint_fiducials --ct-path <DICOM directory or image file> [--output-path <path>]
    uv run -m reg23_experiments.inpaint_fiducials --xray-path <DICOM file or image file> [--output-path <path>]

For DICOM input, every output image inherits all the metadata of its source image, including its Series Instance UID;
only the pixel values, the SOP Instance UIDs, and the elements marking the image as derived are changed (see
`reg23_experiments.io.dicom_derived`).
"""
