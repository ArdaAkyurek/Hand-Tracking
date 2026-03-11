import cv2
import mediapipe as mp
import math

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

# İki nokta arası mesafeyi ölçen çok daha temiz matematiksel fonksiyon (Pisagor / Hipotenüs)
def get_distance(p1, p2):
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])

with mp_hands.Hands(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7) as hands:

    while cap.isOpened():
        success, image = cap.read()
        if not success:
            break

        image = cv2.flip(image, 1)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = hands.process(image_rgb)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                
                lmList = []
                for id, lm in enumerate(hand_landmarks.landmark):
                    h, w, c = image.shape
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    lmList.append([cx, cy])
                
                # 21 noktanın tamamı ekrandaysa hesaplamaya başla
                if len(lmList) == 21: 
                    fingers = []
                    
                    # --- SABİT REFERANS NOKTALARI ---
                    wrist = lmList[0] # Bilek (Tüm parmaklar için ana referans)
                    pinky_base = lmList[17] # Serçe parmak kökü (Başparmak için referans)
                    
                    # 1. BAŞPARMAK KONTROLÜ
                    # Başparmak ucu, serçe parmak köküne kendi alt boğumundan daha uzaksa açıktır
                    thumb_tip = lmList[4]
                    thumb_ip = lmList[3]
                    if get_distance(thumb_tip, pinky_base) > get_distance(thumb_ip, pinky_base):
                        fingers.append(1)
                    else:
                        fingers.append(0)
                        
                    # 2. DİĞER 4 PARMAK KONTROLÜ
                    # Parmak ucu, bileğe kendi alt boğumundan daha uzaksa açıktır
                    tips = [8, 12, 16, 20] # Uç noktalar (İşaret, Orta, Yüzük, Serçe)
                    pips = [6, 10, 14, 18] # Orta boğumlar
                    
                    for i in range(4):
                        if get_distance(lmList[tips[i]], wrist) > get_distance(lmList[pips[i]], wrist):
                            fingers.append(1)
                        else:
                            fingers.append(0)
                    
                    # Ekrana Yazdırma
                    totalFingers = fingers.count(1)
                    
                    if totalFingers == 0:
                        cv2.putText(image, "YUMRUK", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 255), 5)
                    else:
                        cv2.putText(image, f"Acik Parmak: {totalFingers}", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 5)

        cv2.imshow('Mini Proje 1 - Akilli El Takibi', image)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()