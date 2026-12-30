# Import cv2 once at startup. If its first import happens lazily later (e.g. from a
# worker thread), the frozen macOS build raises "recursion is detected during loading
# of cv2 binary extensions".
try:
    import cv2  # noqa: F401
except Exception as e:
    print(f"[QuantUS] Warning: cv2 pre-import failed: {e}")
