"""
Command-line tool that removes spherical, high-attenuation fiducial markers from a CT by inpainting, and saves the
result as a new CT. See `reg23_experiments.ops.inpaint` for the method.

Usage (from the repository root, so that `logging.conf` is found):

    uv run -m reg23_experiments.inpaint_fiducials --ct-path <DICOM directory or image file> [--output-path <path>]

For a DICOM series, every output slice inherits all the metadata of its source slice, including its Series Instance
UID; only the pixel values, the SOP Instance UIDs, and the elements marking the image as derived are changed (see
`reg23_experiments.io.dicom_derived`).
"""
