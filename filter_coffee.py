"""Optional calibration ONLY for the known Le2i Coffee_room setup (320x240)."""


def keep_people(detections):
    # Detector repeatedly sees the left row of chairs as a person.
    return [
        row
        for row in detections
        if not (
            10 <= row[0] <= 25
            and 94 <= row[1] <= 116
            and 43 <= row[2] <= 93
            and 197 <= row[3] <= 240
        )
    ]
