# EyeBeamScreen
Mediapipeを用い，視線位置をウェブカメラの単眼で取得．画面に投影する．またクリック位置とその瞬間の視線データを照合しキャリブレーションを繰り返す．

<img width="640" height="400" alt="image" src="https://github.com/user-attachments/assets/32ee9afc-647c-4756-9756-242203664fd3" />

↑ うまごんを凝視

9点キャリブレーションの後，画面上への投影を開始する
※振り向きにまだ弱いため，Headの方向に対応できるよう改良中


Pythonは3.10~3.12推奨，Mediapipeのインストールが必要
