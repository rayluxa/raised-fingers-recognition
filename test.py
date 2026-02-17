import sys
print(f"🐍 Python: {sys.version}")

try:
    import cv2
    print(f"✅ OpenCV: {cv2.__version__}")
except ImportError as e:
    print(f"❌ OpenCV ошибка: {e}")

try:
    import mediapipe as mp
    print(f"✅ MediaPipe: {mp.__version__}")
    if hasattr(mp, 'solutions'):
        print("✅ MediaPipe solutions работает!")
    else:
        print("❌ MediaPipe solutions НЕ работает!")
except ImportError as e:
    print(f"❌ MediaPipe ошибка: {e}")

print("\n🎉 Всё готово для работы!")