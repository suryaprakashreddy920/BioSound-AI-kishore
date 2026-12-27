from pathlib import Path

APP_NAME = "BioSound AI"
APP_SUBTITLE = "AI-Powered Biodiversity & Wildlife Sound Monitoring System"
PROJECT_ROOT = Path(__file__).resolve().parent
ASSET_DIR = PROJECT_ROOT / "assets"
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
DATABASE_PATH = DATA_DIR / "biosound.sqlite3"
MODEL_PATH = MODEL_DIR / "birdcnn_v1.pt"
CLASS_LABELS_PATH = MODEL_DIR / "class_labels.json"
CLASS_METADATA_PATH = MODEL_DIR / "class_metadata.json"

SUPPORTED_AUDIO_TYPES = ("wav", "mp3", "flac")
MAX_UPLOAD_MB = 25
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_AUDIO_SECONDS = 120
TARGET_SAMPLE_RATE = 32_000
CLIP_SECONDS = 5
N_MELS = 128
N_MFCC = 20
MODEL_VERSION = "birdcnn-v1"

DEMO_SPECIES = [
    {
        "common_name": "Black-capped Chickadee",
        "scientific_name": "Poecile atricapillus",
        "habitat": "Mixed and deciduous woodland across North America.",
        "call": "A clear, whistled fee-bee and a distinctive chick-a-dee-dee-dee call.",
        "description": "A small, curious woodland songbird with a black cap and bib.",
        "image_url": "https://images.unsplash.com/photo-1552728089-57bdde30beb3?auto=format&fit=crop&w=900&q=82",
    },
    {
        "common_name": "Northern Cardinal",
        "scientific_name": "Cardinalis cardinalis",
        "habitat": "Woodland edges, gardens, and dense shrubland in eastern North America.",
        "call": "A varied series of clear whistles and sharp metallic chips.",
        "description": "A familiar crested songbird; males are vivid red and females are warm brown.",
        "image_url": "https://images.unsplash.com/photo-1474511320723-9a56873867b5?auto=format&fit=crop&w=900&q=82",
    },
    {
        "common_name": "American Robin",
        "scientific_name": "Turdus migratorius",
        "habitat": "Open woodland, lawns, parks, and gardens throughout North America.",
        "call": "A cheerful, rising and falling carol, often heard at dawn.",
        "description": "A thrush with a rusty orange breast that often forages on open ground.",
        "image_url": "https://images.unsplash.com/photo-1444464666168-49d633b86797?auto=format&fit=crop&w=900&q=82",
    },
    {
        "common_name": "Song Sparrow",
        "scientific_name": "Melospiza melodia",
        "habitat": "Brushy edges, wetlands, and open habitats across North America.",
        "call": "A short introductory note followed by a varied, trilled phrase.",
        "description": "A streaked, adaptable sparrow whose song varies across its range.",
        "image_url": "https://images.unsplash.com/photo-1480044965905-02098d419e96?auto=format&fit=crop&w=900&q=82",
    },
    {
        "common_name": "House Wren",
        "scientific_name": "Troglodytes aedon",
        "habitat": "Gardens, woodland edges, and scrub across the Americas.",
        "call": "A lively cascade of bubbling, rattling notes.",
        "description": "A small brown wren with a remarkably energetic, complex song.",
        "image_url": "https://images.unsplash.com/photo-1452570053594-1b985d6ea890?auto=format&fit=crop&w=900&q=82",
    },
    {
        "common_name": "Common Blackbird",
        "scientific_name": "Turdus merula",
        "habitat": "Gardens, parks, woodland, and hedgerows across Europe and Asia.",
        "call": "A mellow, fluting song and sharp alarm calls.",
        "description": "A widespread thrush; adult males are glossy black with a yellow bill.",
        "image_url": "https://images.unsplash.com/photo-1444464666168-49d633b86797?auto=format&fit=crop&w=900&q=82",
    },
    {
        "common_name": "Eurasian Blue Tit",
        "scientific_name": "Cyanistes caeruleus",
        "habitat": "Deciduous woodland, parks, and gardens in Europe and western Asia.",
        "call": "High-pitched, lively trills and repeated chi-chi calls.",
        "description": "A compact tit with a blue crown and bright yellow underparts.",
        "image_url": "https://images.unsplash.com/photo-1552728089-57bdde30beb3?auto=format&fit=crop&w=900&q=82",
    },
    {
        "common_name": "Oriental Magpie-Robin",
        "scientific_name": "Copsychus saularis",
        "habitat": "Open woodland, gardens, and settlements across South and Southeast Asia.",
        "call": "A clear, varied song with whistles, trills, and imitations.",
        "description": "A bold, long-tailed songbird often heard near homes and gardens.",
        "image_url": "https://images.unsplash.com/photo-1480044965905-02098d419e96?auto=format&fit=crop&w=900&q=82",
    },
    {
        "common_name": "Asian Koel",
        "scientific_name": "Eudynamys scolopaceus",
        "habitat": "Woodland, orchards, and leafy urban areas in South and Southeast Asia.",
        "call": "A far-carrying, repeated koo-ooo call, especially in the breeding season.",
        "description": "A large brood-parasitic cuckoo; males are glossy blue-black.",
        "image_url": "https://images.unsplash.com/photo-1452570053594-1b985d6ea890?auto=format&fit=crop&w=900&q=82",
    },
    {
        "common_name": "Great Tit",
        "scientific_name": "Parus major",
        "habitat": "Woodland, parks, and gardens across Europe, North Africa, and Asia.",
        "call": "A repeated, ringing two-note song with considerable local variation.",
        "description": "A large tit with a black head and a bright yellow breast.",
        "image_url": "https://images.unsplash.com/photo-1552728089-57bdde30beb3?auto=format&fit=crop&w=900&q=82",
    },
    {
        "common_name": "Cattle Egret",
        "scientific_name": "Bubulcus ibis",
        "habitat": "Grassland, wetlands, and agricultural fields in warm regions worldwide.",
        "call": "A low, raspy croak at nesting sites; usually quiet while foraging.",
        "description": "A white egret often seen following livestock or farm machinery.",
        "image_url": "https://images.unsplash.com/photo-1444464666168-49d633b86797?auto=format&fit=crop&w=900&q=82",
    },
    {
        "common_name": "White-throated Kingfisher",
        "scientific_name": "Halcyon smyrnensis",
        "habitat": "Wetlands, farmland, and open country across South and Southeast Asia.",
        "call": "A loud, harsh rattling chatter often delivered in flight.",
        "description": "A striking blue, chestnut, and white kingfisher found far from water as well as near it.",
        "image_url": "https://images.unsplash.com/photo-1474511320723-9a56873867b5?auto=format&fit=crop&w=900&q=82",
    },
]

SPECIES_BY_COMMON_NAME = {
    item["common_name"]: item for item in DEMO_SPECIES
}
