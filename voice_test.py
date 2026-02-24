import pyttsx3

engine = pyttsx3.init()

for i, v in enumerate(engine.getProperty('voices')):
    print(i, v.name)
    engine.setProperty('voice', v.id)
    engine.say(f"This is voice number {i}")

engine.runAndWait()
