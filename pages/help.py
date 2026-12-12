import streamlit as st

from src.ui.components import footer, page_header


def main():
    page_header("Help and how to use", "Everything you need for a good first recognition.", eyebrow="Guide")
    st.markdown("""
### Using the camera
1. Open **Live Recognition** and press **START**.
2. Allow camera access when your browser asks. Camera access only works on HTTPS or localhost.
3. Keep your hand fully in frame, well lit, against a plain background.
4. When the large letter turns green and shows *Confirmed*, press **Capture letter**.
   Or enable *Auto-capture* in settings and hold the sign steady.
5. Remove your hand (or change sign) between letters; a held sign is captured once.

### Building a sentence
Use **Space**, **Delete** and **Clear**. On the **Sentence Builder** page you can also edit the text directly,
press **Speak** to hear it, and **Copy text** to copy it.

### If something does not work
- **No video:** check the browser's camera permission (lock icon in the address bar) and that no other app is using the camera.
- **Stream will not connect:** some school or office networks block WebRTC. Use **Snapshot mode** instead.
- **Letter keeps changing:** improve lighting, move the hand a little farther away, or raise the confidence threshold.
- **No speech:** your browser needs an installed voice; check the device volume.
- **"Models are not trained yet":** run the training commands shown on the page.
""")
    footer()


main()
