"""Every fixed number the pipeline uses, in one place.

Values marked APP must match the Smart Ball iPhone app (repo smart-ball, ball-life/).
Values marked DECISION come from the framework v3 decisions table. Change them only
after the decision changes, and say so in the commit message.
"""

# --- APP: what the Smart Ball app sends (ball-life/PhotoCheck.swift, Camera.swift) ---
APP_UPLOAD_LONG_SIDE = 1024   # kCGImageSourceThumbnailMaxPixelSize
APP_JPEG_QUALITY = 90         # kCGImageDestinationLossyCompressionQuality 0.9 (PIL scale; not bit-exact with iOS)
GUIDE_FRACTION = 0.39         # guide circle diameter / frame width (iPhone 14 and 16)

# APP: on-device photo checks (PhotoCheck.Thresholds)
QC_MIN_BRIGHTNESS = 0.18
QC_MAX_BRIGHTNESS = 0.92
QC_MAX_GLARE = 0.06
QC_MIN_SHARPNESS = 0.001
QC_WIDTH = 192                # stats run on a 192 px wide copy
QC_GLARE_LUMA = 0.97

# --- Collector app (ball-life-scan) data format ---
ANGLES = ("angle1.jpg", "angle2.jpg", "angle3.jpg", "angle4.jpg")
RETIRE_REASONS = (
    "Shape lost", "Seam damage", "Surface damage",
    "Umpire would replace", "Fixed limit reached",  # "Other: <text>" is also allowed
)

# DECISION 1 + 16: these reasons do not mark the end of the ball's real life.
# The ball is right-censored: true life >= end_delivery.
CENSORED_REASONS = ("Fixed limit reached",)

# Special Ball IDs (DECISION 7 and framework v2 section 5)
GREY_CARD_PREFIX = "GREY"     # grey-card reference sets
HANDHELD_SUFFIX = "-H"        # hand-held sets of a rig ball, e.g. R-001-H (train + test)

# --- Crop (DECISION 11) ---
CROP_MARGIN = 0.10            # square side = ball diameter * (1 + 2 * margin)
STORE_SIZE = 512              # crops stored on disk at this size (PNG, lossless)
MODEL_SIZE = 224              # default model input; ablate 224 / 288

# Circle search: radius as a share of the image width, around the guide circle.
# Tuned on ball 1 (48 field photos): the ball radius was 0.15 to 0.21 of the width.
BALL_RADIUS_MIN = 0.13
BALL_RADIUS_MAX = 0.25
BALL_MAX_OFFSET = 0.30        # ball centre at most this share of the width from the frame centre
HOUGH_PARAM2 = 20             # Hough accumulator threshold (lower = more candidates)
HOUGH_WORK_WIDTH = 512        # circle detection runs on a copy this wide

# --- Background mask (anti-leak). Field photos have grass, soil, hands behind the ball;
# the model must not learn life from the background.
BG_MASK = True                # model_input() greys out everything outside the ball circle
MASK_WORK_SIZE = 256          # GrabCut runs on a copy this size
MASK_R_MIN = 0.55             # GrabCut circle is kept only if: radius in this share of the Hough radius,
MASK_R_MAX = 1.08
MASK_MAX_SHIFT = 0.45         # centre within this share of the Hough radius,
MASK_MIN_FILL = 0.70          # and ball region >= this share of the circle area (round)
MASK_FEATHER = 2.0            # soft edge, px at STORE_SIZE
MASK_FILL = (124, 116, 104)   # ImageNet mean: neutral for pretrained backbones
