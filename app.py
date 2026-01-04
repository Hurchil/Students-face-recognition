# app.py
import cv2
import numpy as np
import face_recognition
import os
import pickle
from flask import Flask, render_template, request, redirect, url_for, Response
from werkzeug.utils import secure_filename

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'images'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Fichier pour stocker les encodings de manière persistante
ENCODINGS_FILE = 'encodings.pickle'

# Créer le dossier si non existant
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Fonction pour vérifier les extensions autorisées
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Fonction pour charger les encodings et noms depuis le pickle (ou recalculer si nécessaire)
def load_encodings():
    if os.path.exists(ENCODINGS_FILE):
        with open(ENCODINGS_FILE, 'rb') as f:
            data = pickle.load(f)
            return data['encodings'], data['names']
    else:
        return [], []

# Fonction pour sauvegarder les encodings dans le pickle
def save_encodings(encodings, names):
    data = {'encodings': encodings, 'names': names}
    with open(ENCODINGS_FILE, 'wb') as f:
        pickle.dump(data, f)

# Charger les encodings initiaux
known_encodings, known_names = load_encodings()

# Page principale : Gestion des enregistrements
@app.route('/', methods=['GET', 'POST'])
def index():
    global known_encodings, known_names
    
    if request.method == 'POST':
        # Vérifier si le fichier et le nom sont présents
        if 'file' not in request.files or 'name' not in request.form:
            return redirect(request.url)
        
        file = request.files['file']
        name = request.form['name'].strip()
        
        if file.filename == '' or name == '':
            return redirect(request.url)
        
        if file and allowed_file(file.filename):
            # Sécuriser le nom du fichier avec le nom de la personne
            filename = secure_filename(f"{name}.{file.filename.rsplit('.', 1)[1].lower()}")
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Encoder l'image
            img = cv2.imread(filepath)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            encoding = face_recognition.face_encodings(img_rgb)[0]
            
            # Ajouter à la liste
            known_encodings.append(encoding)
            known_names.append(name)
            
            # Sauvegarder les encodings
            save_encodings(known_encodings, known_names)
            
            return redirect(url_for('index'))
    
    # Lister les personnes enregistrées (basé sur les noms connus)
    registered = list(set(known_names))  # Éviter les doublons si jamais
    
    return render_template('index.html', registered=registered)

# Suppression d'une personne
@app.route('/delete/<name>')
def delete(name):
    global known_encodings, known_names
    
    # Trouver et supprimer les fichiers correspondants
    for filename in os.listdir(UPLOAD_FOLDER):
        if filename.startswith(name + '.'):
            os.remove(os.path.join(UPLOAD_FOLDER, filename))
    
    # Supprimer des listes en mémoire
    indices_to_remove = [i for i, n in enumerate(known_names) if n == name]
    for index in sorted(indices_to_remove, reverse=True):
        del known_encodings[index]
        del known_names[index]
    
    # Sauvegarder les mises à jour
    save_encodings(known_encodings, known_names)
    
    return redirect(url_for('index'))

# Page pour la reconnaissance en temps réel
@app.route('/video')
def video():
    return render_template('video.html')

# Fonction pour générer les frames du stream vidéo avec reconnaissance
def gen_frames():
    global known_encodings, known_names
    
    cap = cv2.VideoCapture(0)  # Ouvrir la caméra
    
    while True:
        success, frame = cap.read()
        if not success:
            break
        
        # Réduire la taille pour accélérer
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
        
        # Trouver les visages et encodings
        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
        
        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            # Comparer avec les connus
            matches = face_recognition.compare_faces(known_encodings, face_encoding)
            name = "Inconnu"
            
            face_distances = face_recognition.face_distance(known_encodings, face_encoding)
            if len(face_distances) > 0:
                best_match_index = np.argmin(face_distances)
                if matches[best_match_index]:
                    name = known_names[best_match_index]
            
            # Dessiner le cadre (multiplier par 4 car on a réduit)
            top *= 4
            right *= 4
            bottom *= 4
            left *= 4
            
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)  # Cadre vert
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 255, 0), cv2.FILLED)
            cv2.putText(frame, name, (left + 6, bottom - 6), cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 1)
        
        # Encoder en JPEG
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

# Route pour le stream vidéo
@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(debug=True)