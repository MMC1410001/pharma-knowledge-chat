import uuid
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance
import google.generativeai as genai
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Check if API key is available
api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    raise ValueError(
        "GOOGLE_API_KEY environment variable is not set. "
        "Please set it or create a .env file with your Google API key. "
        "Get your API key from: https://makersuite.google.com/app/apikey"
    )

# Configure Gemini embedding model
genai.configure(api_key=api_key)

def get_embedding(text: str):
    """Generate embedding vector for given text using Gemini."""
    emb = genai.embed_content(
        model="models/embedding-001",
        content=text,
        task_type="retrieval_document"
    )
    return emb["embedding"]

# Connect to Qdrant (no API key, direct URL)
qdrant_client = QdrantClient(url="http://203.0.113.10:6333")

# Ensure collection exists
collection_name = "product_res"
qdrant_client.recreate_collection(
    collection_name=collection_name,
    vectors_config=VectorParams(size=768, distance=Distance.COSINE)
)

def insert_product_kb(product_name: str, blocks: list):
    """
    Insert KB blocks into Qdrant for a given product.
    Each block is inserted as a separate point.
    """
    points = []
    for block in blocks:
        vector = get_embedding(block)
        payload = {
            "product": product_name.lower(),
            "description": block
        }
        points.append(
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload=payload
            )
        )
    qdrant_client.upsert(
        collection_name=collection_name,
        wait=True,
        points=points
    )
    print(f"✅ Inserted {len(points)} KB blocks for '{product_name}'")

# -------------------------
# Example: Acmevita blocks
# -------------------------
acmevita_blocks = [
    "TITLE: Acmevita Tablet 20\n[GENERAL]\nAcmevita Tablet 20 is a herbal formulation used to support male reproductive health. It enhances stamina, strength, and vitality by improving blood circulation, balancing hormones, and boosting testosterone levels. It also promotes reproductive wellness and overall health.\nSOURCE=Product Monograph ; SOURCE_DATE=2024-11-15",

    "TITLE: Acmevita Tablet 20\n[INGREDIENTS]\n- Mucuna Pruriens: natural source of L-DOPA, enhances libido and sperm quality.\n- Withania Somnifera (Ashwagandha): adaptogen for stress reduction, stamina, fertility.\n- Glycyrrhiza Glabra (Licorice): anti-inflammatory, immune support, cortisol regulation.\n- Myristica Fragrans (Nutmeg): aphrodisiac, calming, improves circulation.\n- Tribulus Terrestris: testosterone support, stamina, athletic performance.\n- Other: Tinospora Cordifolia, Ipomoea Digitata, Curculigo Orchioides, stabilizers.\nSOURCE=Product Monograph ; SOURCE_DATE=2024-11-15",

    "TITLE: Acmevita Tablet 20\n[USES]\n- Supports male reproductive health (libido, erectile quality, premature ejaculation).\n- Boosts energy and stamina.\n- Reduces stress and anxiety.\n- Improves fertility and sperm quality.\n- Provides hormonal balance and testosterone support.\n- Supports cardiovascular and immune health.\nSOURCE=Product Monograph ; SOURCE_DATE=2024-11-15",

    "TITLE: Acmevita Tablet 20\n[DOSAGE]\nRecommended use: Take three tablets per day, or as prescribed by a healthcare professional.\nDo not exceed the recommended dose.\nSOURCE=Label ; SOURCE_DATE=2024-11-15",

    "TITLE: Acmevita Tablet 20\n[SAFETY_LABEL]\n- Adult use only.\n- Not intended for pediatric populations.\n- Pregnant or lactating women and patients with conditions should consult a doctor.\n- Discontinue if side effects occur.\n- Product is not intended to diagnose, treat, cure, or prevent any disease.\nSOURCE=Label ; SOURCE_DATE=2024-11-15\n\n[SAFETY_FIELD]\n- Some HCP reports mention mild nausea at initiation.\nNOTE=Field feedback (not label)",

    "TITLE: Acmevita Tablet 20\n[ADDITIONAL]\n- Good to know: Supports vigour and vitality.\n- Tips: Stay hydrated, pair with a balanced diet, avoid alcohol.\n- Concerns addressed: vigour, vitality, libido, stress, male reproductive health.\nSOURCE=Marketing Leaflet ; SOURCE_DATE=2024-11-15"
]

# Insert Acmevita KB into product_res
insert_product_kb("acmevita", acmevita_blocks)


# -------------------------
# Example: Acmecal-D blocks
# -------------------------
acmecal_d_blocks = [
    "TITLE: Acmecal-D Strawberry Flavour Suspension 200ml\n[GENERAL]\nAcmecal-D Strawberry Flavour Suspension 200ml is a dietary supplement used for promoting bone and joint health. It is formulated with Calcium, Phosphorus, and Vitamin D3 to support the management of deficiencies. It helps maintain strong bones and teeth, enhances muscle function, improves skeletal health, and supports immune system function.\nSOURCE=Product Monograph ; SOURCE_DATE=2024-11-15",

    "TITLE: Acmecal-D Strawberry Flavour Suspension 200ml\n[INGREDIENTS]\n- Micro Crystalline Hydroxyapatite Complex (MCHC): Bioavailable calcium + phosphorus, supports bone formation and repair.\n- Calcium: Strengthens bones, supports muscle, heart rhythm, and nerve signalling.\n- Phosphorus: Works with calcium to form bones/teeth, supports energy production, kidney and muscle function.\n- Vitamin D3 (Cholecalciferol): Enhances calcium/phosphorus absorption, optimises bone density and muscle function.\nSOURCE=Product Monograph ; SOURCE_DATE=2024-11-15",

    "TITLE: Acmecal-D Strawberry Flavour Suspension 200ml\n[USES]\n- Supports bone and joint health.\n- Helps manage mild symptoms of bone-related conditions like osteoporosis.\n- Promotes muscle strength, recovery, and function.\n- Enhances immune system health.\n- Supports healthy growth in pregnancy and childhood.\n- May help manage mild symptoms of renal osteodystrophy by maintaining mineral balance.\nSOURCE=Product Monograph ; SOURCE_DATE=2024-11-15",

    "TITLE: Acmecal-D Strawberry Flavour Suspension 200ml\n[DOSAGE]\nRecommended use: Take 1–2 teaspoons once daily, or as directed by a physician.\nShake well before use. Do not exceed recommended dose.\nSOURCE=Label ; SOURCE_DATE=2024-11-15",

    "TITLE: Acmecal-D Strawberry Flavour Suspension 200ml\n[SAFETY_LABEL]\n- Read the label carefully before use.\n- Keep out of reach of children.\n- Store below 25°C in a cool, dry place, away from direct sunlight and moisture.\n- Discontinue use and consult a physician if side effects occur.\n- Not intended to diagnose, treat, cure, or prevent any disease.\nSOURCE=Label ; SOURCE_DATE=2024-11-15",

    "TITLE: Acmecal-D Strawberry Flavour Suspension 200ml\n[ADDITIONAL]\n- Good to know: Vitamin D enhances calcium absorption; flavoured suspension makes it easier for children and adults.\n- Tips: Shake well before each use, follow prescribed dosage, ensure sunlight exposure for natural Vitamin D, stay hydrated to avoid constipation.\n- Concerns addressed: Bone health, joint health, muscle function, immune support, chronic conditions.\nSOURCE=Marketing Leaflet ; SOURCE_DATE=2024-11-15"
]

# Insert Acmecal-D KB into product_res
insert_product_kb("Acmecal-D", acmecal_d_blocks)




# -------------------------
# Example: Acmezith blocks
# -------------------------
acmezith_blocks = [
    "TITLE: Acmezith Tablet 3\n[GENERAL]\nAcmezith Tablet 3 is used to treat bacterial infections such as respiratory tract infections, skin infections, ear and throat infections, and certain sexually transmitted infections. It belongs to the macrolide antibiotic class and works by inhibiting bacterial growth. It should be taken exactly as prescribed and for the full duration to prevent resistance.\nSOURCE=Product Monograph ; SOURCE_DATE=2024-11-15",

    "TITLE: Acmezith Tablet 3\n[USES]\n- Treats respiratory tract infections (bronchitis, pneumonia, sinusitis).\n- Manages skin and soft tissue infections.\n- Useful in ear infections (acute otitis media).\n- Treats throat and tonsil infections.\n- Helps manage sexually transmitted infections, genital ulcer disease, and acute pelvic inflammatory disease.\nSOURCE=Product Monograph ; SOURCE_DATE=2024-11-15",

    "TITLE: Acmezith Tablet 3\n[DIRECTIONS]\n- Swallow tablet whole with water, do not crush or chew.\n- May be taken with or without food (food can reduce stomach upset).\n- Always complete full course as prescribed.\n- Route of administration: Oral.\nSOURCE=Label ; SOURCE_DATE=2024-11-15",

    "TITLE: Acmezith Tablet 3\n[SIDE_EFFECTS]\nCommon: Nausea, vomiting, headache, dizziness, stomach pain.\nManagement tips: Take with food to reduce nausea and stomach discomfort.\nSeek medical help if symptoms persist or worsen.\nSOURCE=Pharmacovigilance ; SOURCE_DATE=2024-11-15",

    "TITLE: Acmezith Tablet 3\n[MEDICINE_ACTIVITY]\n- Active Ingredient: Azithromycin  .\n- Mechanism: Inhibits bacterial protein synthesis by binding to the 50S ribosomal subunit, preventing bacterial growth.\n- Also enhances immune clearance by supporting phagocytosis.\nSOURCE=Pharmacology Reference ; SOURCE_DATE=2024-11-15",

    "TITLE: Acmezith Tablet 3\n[SAFETY_WARNINGS]\n- Pregnancy: Use with caution; consult doctor.\n- Breastfeeding: Passes into breast milk, seek medical advice.\n- Alcohol: Avoid during treatment (risk of dizziness and liver stress).\n- Liver/Kidney: Use with caution if pre-existing issues.\n- Driving: May cause dizziness, avoid driving if unwell.\n- Allergy: Contraindicated in macrolide antibiotic allergy.\n- Pediatric: Use only under medical supervision in children <18.\n- Elderly: Increased risk of liver/kidney side effects, caution >70.\nSOURCE=Label + Clinical Guidelines ; SOURCE_DATE=2024-11-15",

    "TITLE: Acmezith Tablet 3\n[INTERACTIONS]\n- Drug–Drug: Interacts with antacids (Al/Mg hydroxide), antiarrhythmics (amiodarone, dofetilide), and other macrolides (erythromycin, clarithromycin).\n- Drug–Food: Citrus fruits may reduce effectiveness.\n- Drug–Disease: Use with caution in liver disease, prolonged QT interval, myasthenia gravis.\nSOURCE=Drug Interaction Monograph ; SOURCE_DATE=2024-11-15",

    "TITLE: Acmezith Tablet 3\n[DOSAGE]\n- Daily dose depends on infection type and severity (per physician guidance).\n- Overdose: May cause nausea, dizziness, stomach upset; seek medical advice.\n- Missed dose: Take as soon as remembered, skip if near next dose. Do not double dose.\nSOURCE=Label ; SOURCE_DATE=2024-11-15",

    "TITLE: Acmezith Tablet 3\n[STORAGE]\n- Store at room temperature in original packaging.\n- Keep in a cool, dry place, away from light and moisture.\n- Keep out of reach of children.\nSOURCE=Label ; SOURCE_DATE=2024-11-15",

    "TITLE: Acmezith Tablet 3\n[ADDITIONAL]\n- Diet & Lifestyle: Eat balanced meals rich in fruits and vegetables to support immune system. Practice safe sex when managing STIs.\n- Fact Box: Dosage type = Tablet | Habit Forming = No | Ailments = Bronchitis, Pneumonia, Tonsillitis | Drug Category = Macrolide Antibiotics | Therapeutic Category = Antibacterial.\nSOURCE=Marketing Leaflet ; SOURCE_DATE=2024-11-15"
]

# Insert Acmezith KB into product_res
insert_product_kb("Acmezith", acmezith_blocks)



# -------------------------
# Example:  Acmezyme-AP blocks
# -------------------------
zymor_ap_blocks = [
    "TITLE:  Acmezyme-AP Tablet 10\n[GENERAL]\n Acmezyme-AP Tablet is a pain-relief medicine that combines three active ingredients: Aceclofenac, Paracetamol, and Trypsin Chymotrypsin. It is used to relieve pain, reduce fever, decrease inflammation, and improve recovery by enhancing blood circulation and reducing swelling.\nSOURCE=Product Monograph ; SOURCE_DATE=2024-11-15",

    "TITLE:  Acmezyme-AP Tablet 10\n[USES]\n- Provides pain relief in various conditions.\n- Reduces inflammation, fever, and swelling.\n- Improves healing by enhancing circulation.\nSOURCE=Product Monograph ; SOURCE_DATE=2024-11-15",

    "TITLE:  Acmezyme-AP Tablet 10\n[DIRECTIONS]\n- Take exactly as prescribed by your doctor.\n- Swallow whole, do not chew, crush, or break.\n- Must be taken with food to reduce stomach irritation.\nSOURCE=Label ; SOURCE_DATE=2024-11-15",

    "TITLE:  Acmezyme-AP Tablet 10\n[SIDE_EFFECTS]\nCommon side effects (usually mild and temporary):\n- Nausea\n- Vomiting\n- Heartburn\n- Stomach pain\n- Indigestion\n- Loss of appetite\n- Diarrhea\nSeek medical advice if symptoms persist or worsen.\nSOURCE=Pharmacovigilance ; SOURCE_DATE=2024-11-15",

    "TITLE:  Acmezyme-AP Tablet 10\n[MEDICINE_ACTIVITY]\n- Aceclofenac: Non-steroidal anti-inflammatory drug (NSAID), reduces pain and inflammation by blocking prostaglandin synthesis.\n- Paracetamol: Analgesic and antipyretic, reduces pain and fever by inhibiting chemical messengers in the brain.\n- Trypsin Chymotrypsin: Proteolytic enzymes that break down proteins, improve absorption, reduce swelling (edema), and enhance blood circulation to the affected area.\nSOURCE=Pharmacology Reference ; SOURCE_DATE=2024-11-15",

    "TITLE:  Acmezyme-AP Tablet 10\n[SAFETY_WARNINGS]\n- Take only under medical supervision.\n- Avoid alcohol during treatment (increases risk of stomach irritation and liver damage).\n- Patients with liver, kidney, or gastrointestinal disorders should use with caution.\n- Pregnant or breastfeeding women must consult a doctor before use.\n- Not intended for long-term use unless prescribed.\nSOURCE=Label + Clinical Guidelines ; SOURCE_DATE=2024-11-15"
]

# Insert  Acmezyme-AP KB into product_res
insert_product_kb("Acmezyme-ap", zymor_ap_blocks)
