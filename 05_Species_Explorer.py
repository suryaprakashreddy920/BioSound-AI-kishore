import streamlit as st

from database import get_species
from ui import page_header

page_header(
    "FIELD GUIDE",
    "Species explorer",
    "Search the demo species catalog for common calls, habitats, and observation counts.",
)

species = get_species()
query = st.text_input("Search common or scientific names", placeholder="Try chickadee, Turdus, or woodland")
habitats = sorted({item.strip() for value in species["habitat"] for item in value.split(",")})
selected_habitat = st.selectbox("Filter by habitat phrase", ["All habitats", *habitats])

filtered = species.copy()
if query.strip():
    mask = (
        filtered["common_name"].str.contains(query.strip(), case=False, na=False)
        | filtered["scientific_name"].str.contains(query.strip(), case=False, na=False)
        | filtered["habitat"].str.contains(query.strip(), case=False, na=False)
    )
    filtered = filtered[mask]
if selected_habitat != "All habitats":
    filtered = filtered[
        filtered["habitat"].str.contains(selected_habitat, case=False, regex=False, na=False)
    ]

if filtered.empty:
    st.info("No species in the current catalog match that search.")
else:
    cards = st.columns(3)
    for index, (_, bird) in enumerate(filtered.iterrows()):
        with cards[index % 3]:
            with st.container(border=True):
                if bird["image_url"]:
                    st.image(bird["image_url"], width="stretch")
                st.markdown(f"### {bird['common_name']}")
                st.caption(f"*{bird['scientific_name']}*")
                st.write(bird["description"])
                st.markdown(f"**Habitat**  \n{bird['habitat']}")
                st.markdown(f"**Typical call**  \n{bird['call_description']}")
                st.metric("Recorded observations", int(bird["observations"]))
                if bird["last_observed"]:
                    st.caption(f"Most recent label: {bird['last_observed']}")

st.caption(
    "Species cards are an educational starter catalog. Some images are loaded from Unsplash "
    "when online; automated detections may be inaccurate and require expert verification."
)
