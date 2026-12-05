# Webcam PD Meter

Measures pupillary distance (PD) in mm with a regular webcam. MediaPipe finds
the irises, and a small ArUco marker on the forehead gives the mm-per-pixel scale.

**Status:** work in progress.

## Done so far
- Camera calibration (mean reprojection error 0.154 px)
- Live PD in mm using the marker
- Second scale method using average iris size (11.7 mm), for comparison
- Press M to take a 2-second measurement (median), saved to `data/measurements.csv`

## Run
```powershell
pip install -r requirements.txt
python calibrate.py
python make_marker.py
python pd_meter.py --subject S01
```

## Next
- Measure 5–10 people and compare with a manual PD ruler
- Write `analyze.py` for the accuracy results
