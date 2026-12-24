# Security policy

## Reporting a vulnerability

Please do not report vulnerabilities in a public issue. Use one of these ways instead:

* *Report a vulnerability* in the **Security** tab of this repository
* email to **contact@mak8tech.com**

Please do not send recordings, logs or photos of people; a description is enough. You will get an answer within 14 days.

Fixes are made on the `main` branch.

## What is in scope

* the desktop app (`main.py`, `core/`, `ui/`) and the logging and export (`logging_system/`)
* for example: camera images, recordings or logs that are stored or sent without the user's choice, or face recognition
  that is active although it is switched off

## Limits you should know

* Recordings (`recordings/`) and logs (`logs/`) are saved **unencrypted** on your computer. Both are off until you start
  them. Delete them when you no longer need them.
* Photos in `known_faces/` are only used if you switch on face recognition. It is off by default.
* The app switches off the usage statistics of the Ultralytics library. MediaPipe sends performance metrics to Google, but
  no images. See the README section *Privacy*.
* Missing models are downloaded from Ultralytics or Google. Only use model files (`.pt`) from sources you trust, because
  such files can contain program code.
* Detections can be wrong. Do not use the app for monitoring people, for safety decisions or as an emergency system.

Please only film people who know about it and agree.
