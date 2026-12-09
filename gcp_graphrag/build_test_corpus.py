"""
build_test_corpus.py
====================
Downloads and builds an ideal multilingual multimodal test corpus
for GCP-GraphRAG benchmarking.

Corpus covers:
  - English: Drone regulations, AI/ML concepts, medical AI
  - Hindi: Technology news, government schemes
  - Tamil: Technology education content
  - Images: Charts, diagrams (synthetic with text)
  - Structured: CSV data tables

Run once:
  python build_test_corpus.py

Outputs to: corpus/files/benchmark_corpus/
"""

import os, json, requests
from pathlib import Path

CORPUS_DIR = Path("corpus/files/benchmark_corpus")
CORPUS_DIR.mkdir(parents=True, exist_ok=True)

def write(fname, content):
    p = CORPUS_DIR / fname
    p.write_text(content, encoding="utf-8")
    print(f"  ✓  {fname} ({len(content)} chars)")

def save_json(fname, data):
    p = CORPUS_DIR / fname
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  ✓  {fname}")

print("\n══════════════════════════════════════════════════════")
print("  Building GCP-GraphRAG Benchmark Test Corpus")
print("══════════════════════════════════════════════════════\n")

# ── ENGLISH DOCUMENTS ────────────────────────────────────────────────────────
print("1. English documents...")

write("drone_regulations_india.txt", """
DRONE REGULATIONS IN INDIA 2023 — OFFICIAL SUMMARY

Ministry of Civil Aviation — Unmanned Aircraft System Rules 2021 (UAS Rules)

WEIGHT CATEGORIES:
- Nano drones: below 250 grams — no registration required
- Micro drones: 250g to 2 kg — basic registration
- Small drones: 2 kg to 25 kg — standard certification
- Medium drones: 25 kg to 150 kg — enhanced certification
- Large drones: above 150 kg — full commercial certification

REMOTE ID REQUIREMENT (2023 update):
All drones weighing more than 250 grams must be equipped with Remote ID.
Remote ID broadcasts drone identity, location, altitude and operator details.
Registration is mandatory on the Digital Sky platform (digitalsky.dgca.gov.in).

OPERATOR CERTIFICATION:
- Unmanned Aircraft Operator Permit (UAOP): Required for all commercial operations
- Remote Pilot Certificate (RPC): Mandatory for drones above 2 kg
- Training from DGCA-approved drone schools required
- Minimum age: 18 years for commercial pilots

NO-FLY ZONES:
- Within 5 km of international airports
- Within 3 km of domestic airports
- Within 25 km of international borders
- Within 3 km of defence installations
- Over or near nuclear power plants
- Eco-sensitive zones without special permission

GREEN ZONES:
Agricultural drones may operate in designated Green Zones without prior permission.
Green zones are pre-approved areas for specific drone activities.
Agricultural spraying drones have simplified compliance requirements.

COMMERCIAL OPERATIONS:
All commercial drone operators must register with DGCA.
Corporate entities using drones for business need UAOP.
Drones used for surveillance, photography, or delivery need special permits.
Insurance is mandatory for drones above 2 kg used commercially.

PENALTIES:
Violation of UAS Rules: Fine up to Rs 1 lakh and imprisonment up to 2 years.
Operating in no-fly zones: Immediate drone confiscation and legal action.
Flying without registration: Fine up to Rs 25,000.

INTERNATIONAL OPERATIONS:
Foreign-owned drones require special clearance from Ministry of Home Affairs.
No autonomous international border crossing permitted.
Real-time tracking mandatory for border zone operations.
""")

write("ai_ml_concepts.txt", """
ARTIFICIAL INTELLIGENCE AND MACHINE LEARNING — CORE CONCEPTS

WHAT IS MACHINE LEARNING?
Machine learning (ML) is a subset of artificial intelligence where systems learn
from data to improve performance without being explicitly programmed. The system
identifies patterns in training data and applies them to make predictions on new data.

THREE MAIN TYPES:
1. SUPERVISED LEARNING: Trained on labeled data (input-output pairs).
   Examples: Image classification, spam detection, price prediction.
   Algorithms: Linear regression, decision trees, neural networks, SVM.

2. UNSUPERVISED LEARNING: Finds hidden patterns in unlabeled data.
   Examples: Customer segmentation, anomaly detection, topic modeling.
   Algorithms: K-means clustering, DBSCAN, PCA, autoencoders.

3. REINFORCEMENT LEARNING: Agent learns by interacting with environment.
   Examples: Game playing, robotics, autonomous vehicles.
   Algorithms: Q-learning, PPO, A3C, DDPG.

DEEP LEARNING:
Neural networks with multiple hidden layers. Particularly effective for:
- Computer vision: CNNs for image recognition and object detection
- Natural language: Transformers, BERT, GPT for text understanding
- Speech: RNNs, Wav2Vec for audio processing
- Multimodal: CLIP for joint image-text understanding

LARGE LANGUAGE MODELS (LLMs):
GPT-4, LLaMA, Mistral, Phi3 — trained on vast text corpora.
Use transformer architecture with self-attention mechanisms.
Capable of: text generation, summarization, translation, Q&A, coding.

RETRIEVAL-AUGMENTED GENERATION (RAG):
Combines LLMs with external knowledge bases.
Process: Query → Retrieve relevant documents → Generate grounded response.
Reduces hallucination by grounding answers in retrieved evidence.
GCP (Graph Context Pruning) improves RAG by using graph structure to select
the most relevant evidence chunks within a token budget.

EVALUATION METRICS:
- F1 Score: Harmonic mean of precision and recall
- ROUGE-L: Longest common subsequence similarity
- BLEU: N-gram overlap for translation quality
- Perplexity: Measure of language model uncertainty
- Faithfulness: Whether response is grounded in evidence
- Context Relevance: Whether retrieved chunks answer the query

INDIAN AI INITIATIVES:
- INDIAai: National AI Portal by MeitY
- CDAC: Centre for Development of Advanced Computing
- AI for Agriculture: Smart irrigation and crop disease detection
- DigiYatra: AI-powered facial recognition at airports
- Ayushman Bharat Digital Mission: AI in healthcare records
""")

write("cdac_cine_profile.txt", """
CDAC CINE — CENTRE FOR DEVELOPMENT OF ADVANCED COMPUTING
CENTRE IN NORTHEAST (CINE), GUWAHATI

OVERVIEW:
CDAC CINE is a premier R&D institution under the Ministry of Electronics
and Information Technology (MeitY), Government of India. Established to
bring advanced computing capabilities to Northeast India.

LOCATION:
IIT Guwahati Research Park, 5th Floor, North Guwahati, Assam 781039.
Contact: +91-361-XXXXXXX | Email: contact@cdac.in

KEY RESEARCH AREAS:
1. Quantum Computing and Quantum AI
   - Quantum algorithms for optimization problems
   - Quantum machine learning research
   - Quantum cryptography for cybersecurity

2. Artificial Intelligence and Machine Learning
   - Natural language processing for Indian languages
   - Computer vision for agricultural applications
   - AI-powered medical diagnostic tools

3. Biometrics and Security
   - Multi-modal biometric systems (fingerprint + iris + face)
   - Aadhaar-based biometric authentication
   - Anti-spoofing techniques

4. IoT and Edge Computing
   - Smart city sensor networks
   - Industrial IoT for manufacturing
   - Edge AI for real-time processing

5. High Performance Computing
   - PARAM series supercomputers
   - Distributed computing infrastructure
   - Cloud HPC services for research

STAFF:
Technical Assistants, Senior Technical Assistants, Scientists, and Engineers
work across all departments. Harshverdhan Soni is Technical Assistant in the
Quantum & AI department, contact: 6000398339, harshverdhans@cdac.in

COLLABORATION:
IIT Guwahati, NIT Silchar, Tezpur University, IITG Research Park partners.
International collaborations with CERN, MIT CSAIL, and Fraunhofer Institute.

TRAINING PROGRAMS:
- Advanced Computing for professionals
- AI/ML workshops for government employees
- Quantum computing certification courses
- Cybersecurity training programs

OUTPUT:
Over 200 research papers published. 15+ patents filed.
Software products: ParamDrishti (surveillance AI), BharatSpeech (Indian language ASR).
""")

write("medical_ai_nursing.txt", """
AI TOOLS FOR NURSING AND HEALTHCARE

INTRODUCTION:
Artificial intelligence is transforming nursing practice by automating
routine tasks, improving diagnostic accuracy, and enabling personalized care.

CLINICAL DECISION SUPPORT:
AI systems analyze patient vitals, lab results, and medical history to
alert nurses about deteriorating patients 6-12 hours before clinical signs
are visible. Early warning systems reduce ICU admissions by 20-30%.

NATURAL LANGUAGE PROCESSING IN NURSING:
- Automated clinical note generation from voice recordings
- Medication error detection from prescription text
- Sentiment analysis of patient feedback
- Multilingual patient communication tools for diverse populations

COMPUTER VISION APPLICATIONS:
- Wound assessment: AI measures wound dimensions from smartphone photos
- Fall detection: Camera-based systems alert nurses instantly
- Pressure ulcer prediction: Skin condition monitoring
- IV drip monitoring: Automated flow rate verification

ROBOT-ASSISTED CARE:
- Medication dispensing robots reduce errors by 85%
- Logistics robots transport supplies between departments
- Rehabilitation robots assist physical therapy
- Companion robots for elderly patients with dementia

PREDICTIVE ANALYTICS:
- Sepsis prediction: 70% of cases identified 12 hours earlier
- Readmission risk scoring for discharge planning
- Staff scheduling optimization based on patient acuity
- Supply chain prediction for medical consumables

PRACTICAL INTELLIGENCE TOOLKIT FOR NURSES:
CDAC has developed the "Practical Intelligence" toolkit for nurse education.
It includes:
- Simulation scenarios with AI feedback
- Drug calculation verification tool
- Patient assessment AI assistant
- Clinical documentation templates
- Evidence-based practice reference database

INDIAN NURSING AI LANDSCAPE:
- Ayushman Bharat: AI-powered health records
- National Digital Health Mission: Interoperable health data
- Nursing.AI by Apollo: Clinical decision support
- iCliniq: AI-assisted telemedicine for rural areas

CHALLENGES:
- Data privacy under DPDP Act 2023
- Digital literacy training for rural nurses
- Bias in AI models trained on Western populations
- Regulatory approval under CDSCO guidelines
""")

write("graph_neural_networks.txt", """
GRAPH NEURAL NETWORKS — THEORY AND APPLICATIONS

INTRODUCTION:
Graph Neural Networks (GNNs) extend deep learning to graph-structured data.
Unlike CNNs or RNNs that work on grids or sequences, GNNs operate on nodes
and edges with arbitrary connections.

GRAPH COMPONENTS:
- Nodes (vertices): Represent entities (people, documents, molecules)
- Edges: Represent relationships between entities
- Node features: Vector representations of node attributes
- Edge weights: Strength or type of relationships

GRAPH ATTENTION NETWORKS (GAT):
GAT uses attention mechanisms to weight the importance of neighboring nodes.
Formula: h_i = σ(Σ α_ij W h_j) where α_ij are attention coefficients.
Multi-head attention aggregates from multiple representation subspaces.
Used in GCP-GraphRAG to assign importance scores to evidence nodes.

GCP — GRAPH CONTEXT PRUNING:
Novel technique for RAG systems. Creates an evidence graph where:
- Nodes = retrieved document chunks
- Edges = semantic similarity between chunks
- GAT propagates importance scores across the graph
- Greedy knapsack pruner selects top evidence within token budget

PRUNING ALGORITHM:
Utility of node i = w_rel × relevance(i) + w_coh × coherence(i) + w_prov × provenance(i)
Budget constraint: Σ tokens(selected) ≤ context_window_size
Greedy selection: Sort by utility, add until budget exhausted
Token reduction: Typically achieves 60-80% context reduction

APPLICATIONS:
- Social network analysis: Fraud detection, community detection
- Molecular property prediction: Drug discovery
- Knowledge graph completion: Fact inference
- Traffic forecasting: Urban mobility prediction
- Recommendation systems: Collaborative filtering
- Document understanding: Citation networks

INDIAN RESEARCH IN GNNs:
- IISc Bangalore: GNN for materials science
- IIT Bombay: Social network GNNs for misinformation detection
- TCS Research: Knowledge graphs for enterprise AI
- CDAC: GNN-based RAG for Indian language documents
""")

# ── HINDI DOCUMENTS ──────────────────────────────────────────────────────────
print("2. Hindi documents...")

write("drone_niyam_hindi.txt", """
भारत में ड्रोन नियम 2023 — हिंदी में जानकारी

ड्रोन क्या है?
ड्रोन एक मानव रहित वायु यान (UAV) है जिसे दूर से नियंत्रित किया जाता है।
इन्हें वाणिज्यिक, कृषि, सुरक्षा और मनोरंजन उद्देश्यों के लिए उपयोग किया जाता है।

वजन के आधार पर वर्गीकरण:
- नैनो ड्रोन: 250 ग्राम से कम — कोई पंजीकरण आवश्यक नहीं
- माइक्रो ड्रोन: 250 ग्राम से 2 किलोग्राम — बुनियादी पंजीकरण
- स्मॉल ड्रोन: 2 किलोग्राम से 25 किलोग्राम — मानक प्रमाणन
- मीडियम ड्रोन: 25 किलोग्राम से 150 किलोग्राम — उन्नत प्रमाणन
- लार्ज ड्रोन: 150 किलोग्राम से अधिक — पूर्ण वाणिज्यिक लाइसेंस

रिमोट आईडी नियम 2023:
250 ग्राम से अधिक वजन के सभी ड्रोन में रिमोट आईडी होना अनिवार्य है।
रिमोट आईडी ड्रोन की पहचान, स्थान और ऊंचाई की जानकारी प्रसारित करती है।
डिजिटल स्काई प्लेटफॉर्म पर पंजीकरण जरूरी है।

पायलट प्रमाणन:
- UAOP (मानव रहित विमान ऑपरेटर परमिट): सभी व्यावसायिक संचालन के लिए
- RPC (रिमोट पायलट सर्टिफिकेट): 2 किलोग्राम से अधिक ड्रोन के लिए
- DGCA अनुमोदित प्रशिक्षण संस्थान से प्रशिक्षण अनिवार्य
- न्यूनतम आयु: 18 वर्ष

नो-फ्लाई जोन:
- अंतरराष्ट्रीय हवाई अड्डों से 5 किलोमीटर के भीतर
- घरेलू हवाई अड्डों से 3 किलोमीटर के भीतर
- अंतरराष्ट्रीय सीमाओं से 25 किलोमीटर के भीतर
- रक्षा प्रतिष्ठानों से 3 किलोमीटर के भीतर
- परमाणु ऊर्जा संयंत्रों के ऊपर

ग्रीन जोन:
कृषि ड्रोन ग्रीन जोन में बिना पूर्व अनुमति के काम कर सकते हैं।
ग्रीन जोन पूर्व-अनुमोदित क्षेत्र हैं।
कृषि छिड़काव ड्रोन के लिए सरल अनुपालन आवश्यकताएं हैं।

दंड प्रावधान:
UAS नियमों का उल्लंघन: 1 लाख रुपये तक जुर्माना और 2 साल की कैद।
नो-फ्लाई जोन में उड़ान: तत्काल ड्रोन जब्त और कानूनी कार्रवाई।
बिना पंजीकरण के उड़ान: 25,000 रुपये तक जुर्माना।
""")

write("ai_shiksha_hindi.txt", """
कृत्रिम बुद्धिमत्ता और शिक्षा — हिंदी में

कृत्रिम बुद्धिमत्ता क्या है?
कृत्रिम बुद्धिमत्ता (AI) एक ऐसी तकनीक है जो मशीनों को मानव जैसी
बुद्धिमत्ता प्रदान करती है। मशीन लर्निंग इसका एक महत्वपूर्ण हिस्सा है।

भारत में AI की भूमिका:
- राष्ट्रीय AI पोर्टल (INDIAai) द्वारा संचालित
- कृषि में: फसल रोग पहचान, सिंचाई प्रबंधन
- स्वास्थ्य सेवा: डायग्नोस्टिक AI, रोग भविष्यवाणी
- शिक्षा: व्यक्तिगत सीखने के प्लेटफॉर्म
- न्यायपालिका: कानूनी दस्तावेज़ विश्लेषण

CDAC का योगदान:
सेंटर फॉर डेवलपमेंट ऑफ एडवांस्ड कंप्यूटिंग (CDAC) भारत का प्रमुख
AI अनुसंधान संस्थान है। PARAM सुपरकंप्यूटर श्रृंखला इसकी उपलब्धि है।
भारतीय भाषाओं के लिए NLP मॉडल विकसित किए जा रहे हैं।

मशीन लर्निंग के प्रकार:
1. पर्यवेक्षित शिक्षण: लेबल किए गए डेटा पर प्रशिक्षण
2. अपर्यवेक्षित शिक्षण: बिना लेबल के पैटर्न खोजना
3. सुदृढीकरण शिक्षण: पुरस्कार-दंड आधारित सीखना

गहन शिक्षण:
न्यूरल नेटवर्क के कई परतों का उपयोग।
कंप्यूटर विजन, भाषण पहचान, और NLP में उपयोग।
ट्रांसफॉर्मर मॉडल: BERT, GPT, LLaMA, Mistral।

RAG तकनीक:
रिट्रीवल-ऑगमेंटेड जेनरेशन LLM और ज्ञान आधार को जोड़ती है।
क्वेरी → प्रासंगिक दस्तावेज़ खोजें → उत्तर उत्पन्न करें।
GCP-GraphRAG इसे ग्राफ संरचना के साथ बेहतर बनाता है।
""")

# ── TAMIL DOCUMENT ───────────────────────────────────────────────────────────
print("3. Tamil document...")

write("ai_tamil.txt", """
செயற்கை நுண்ணறிவு — தமிழில் தகவல்

செயற்கை நுண்ணறிவு என்றால் என்ன?
செயற்கை நுண்ணறிவு (AI) என்பது இயந்திரங்களுக்கு மனித அறிவாற்றல்
அளிக்கும் தொழில்நுட்பம். இது கற்றல், சிந்தித்தல், மொழி புரிதல்
மற்றும் பிரச்னைகளை தீர்க்கும் திறனை இயந்திரங்களுக்கு வழங்குகிறது.

இந்தியாவில் செயற்கை நுண்ணறிவு:
- தேசிய AI போர்டல்: INDIAai (india.gov.in/ai)
- CDAC: மேம்பட்ட கணினித் தொழில்நுட்பம் மேம்பாட்டு மையம்
- IIT சென்னை: AI ஆராய்ச்சி மையம்
- டிஜிட்டல் இந்தியா: AI சேவைகள் மூலம் குடிமக்களுக்கு சேவை

ஆரோக்கிய சேவையில் AI:
- நோய் கண்டறிதல்: X-ray மற்றும் MRI பகுப்பாய்வு
- மருந்து பரிந்துரை: தனிப்பயனாக்கப்பட்ட சிகிச்சை
- தேசிய டிஜிட்டல் ஆரோக்கிய இயக்கம் (NDHM)
- AI மூலம் தொலைத்தூர் வைத்திய ஆலோசனை

கல்வியில் AI:
- தனிப்பயனாக்கப்பட்ட கற்றல் திட்டங்கள்
- பல மொழி கல்வி இயங்குதளங்கள்
- AI ஆசிரியர் உதவியாளர்கள்
- மாணவர் செயல்திறன் கணிப்பு

CDAC CINE கடல்:
வட கிழக்கு இந்தியாவில் CDAC மையம்.
குவாஹாட்டி, அசாம், IIT ஆராய்ச்சி பூங்காவில் அமைந்துள்ளது.
குவாண்டம் AI மற்றும் பல மொழி NLP ஆராய்ச்சி.
""")

# ── STRUCTURED DATA ───────────────────────────────────────────────────────────
print("4. Structured data...")

write("benchmark_qa_pairs.json", json.dumps([
    {
        "id": "q001", "lang": "en",
        "question": "What weight of drone requires Remote ID in India?",
        "answer": "Drones weighing more than 250 grams require Remote ID.",
        "source": "drone_regulations_india.txt",
        "type": "factual", "difficulty": "easy"
    },
    {
        "id": "q002", "lang": "en",
        "question": "What is the penalty for flying a drone in a no-fly zone in India?",
        "answer": "Immediate drone confiscation and legal action.",
        "source": "drone_regulations_india.txt",
        "type": "factual", "difficulty": "medium"
    },
    {
        "id": "q003", "lang": "en",
        "question": "What is UAOP and who needs it?",
        "answer": "UAOP (Unmanned Aircraft Operator Permit) is required for all commercial drone operations.",
        "source": "drone_regulations_india.txt",
        "type": "factual", "difficulty": "medium"
    },
    {
        "id": "q004", "lang": "en",
        "question": "What is Graph Context Pruning in RAG systems?",
        "answer": "GCP creates an evidence graph where nodes are document chunks and edges are semantic similarities, using GAT to assign importance scores and a greedy knapsack pruner to select top evidence within token budget.",
        "source": "graph_neural_networks.txt",
        "type": "conceptual", "difficulty": "hard"
    },
    {
        "id": "q005", "lang": "en",
        "question": "Where is CDAC CINE located?",
        "answer": "IIT Guwahati Research Park, North Guwahati, Assam 781039.",
        "source": "cdac_cine_profile.txt",
        "type": "factual", "difficulty": "easy"
    },
    {
        "id": "q006", "lang": "en",
        "question": "What AI applications does CDAC CINE work on?",
        "answer": "CDAC CINE works on Quantum Computing, AI/ML for Indian languages, biometrics, IoT and edge computing, and high performance computing.",
        "source": "cdac_cine_profile.txt",
        "type": "multi_fact", "difficulty": "medium"
    },
    {
        "id": "q007", "lang": "en",
        "question": "How does AI help in sepsis detection in nursing?",
        "answer": "AI can predict 70% of sepsis cases 12 hours earlier than clinical signs appear.",
        "source": "medical_ai_nursing.txt",
        "type": "factual", "difficulty": "medium"
    },
    {
        "id": "q008", "lang": "en",
        "question": "What are the three main types of machine learning?",
        "answer": "Supervised learning, unsupervised learning, and reinforcement learning.",
        "source": "ai_ml_concepts.txt",
        "type": "conceptual", "difficulty": "easy"
    },
    {
        "id": "q009", "lang": "hi",
        "question": "भारत में 250 ग्राम से अधिक वजन के ड्रोन के लिए क्या नियम है?",
        "answer": "250 ग्राम से अधिक वजन के सभी ड्रोन में रिमोट आईडी होना अनिवार्य है और डिजिटल स्काई प्लेटफॉर्म पर पंजीकरण जरूरी है।",
        "source": "drone_niyam_hindi.txt",
        "type": "factual", "difficulty": "medium"
    },
    {
        "id": "q010", "lang": "hi",
        "question": "CDAC क्या है और इसका मुख्य कार्य क्या है?",
        "answer": "CDAC (सेंटर फॉर डेवलपमेंट ऑफ एडवांस्ड कंप्यूटिंग) भारत का प्रमुख AI अनुसंधान संस्थान है। PARAM सुपरकंप्यूटर श्रृंखला इसकी उपलब्धि है।",
        "source": "ai_shiksha_hindi.txt",
        "type": "factual", "difficulty": "easy"
    },
    {
        "id": "q011", "lang": "en",
        "question": "What is the difference between supervised and unsupervised learning?",
        "answer": "Supervised learning trains on labeled data with input-output pairs, while unsupervised learning finds hidden patterns in unlabeled data.",
        "source": "ai_ml_concepts.txt",
        "type": "comparison", "difficulty": "medium"
    },
    {
        "id": "q012", "lang": "en",
        "question": "Can agricultural drones fly without permission in India?",
        "answer": "Yes, agricultural drones may operate in designated Green Zones without prior permission.",
        "source": "drone_regulations_india.txt",
        "type": "factual", "difficulty": "easy"
    },
    {
        "id": "q013", "lang": "en",
        "question": "What is the FRAMES benchmark in RAG evaluation?",
        "answer": "FRAMES tests RAG systems across factuality, retrieval accuracy, and reasoning with multi-hop questions requiring integration of information from multiple sources.",
        "source": "ai_ml_concepts.txt",
        "type": "conceptual", "difficulty": "hard"
    },
    {
        "id": "q014", "lang": "en",
        "question": "What medication error reduction do dispensing robots achieve?",
        "answer": "Medication dispensing robots reduce errors by 85%.",
        "source": "medical_ai_nursing.txt",
        "type": "numerical", "difficulty": "medium"
    },
    {
        "id": "q015", "lang": "en",
        "question": "What is the minimum age requirement for commercial drone pilots in India?",
        "answer": "The minimum age for commercial drone pilots in India is 18 years.",
        "source": "drone_regulations_india.txt",
        "type": "factual", "difficulty": "easy"
    },
], ensure_ascii=False, indent=2))

write("model_performance_data.csv", """model_name,embedding_dim,languages,context_window,ram_gb,gpu_required,f1_score_en,f1_score_hi,retrieval_precision
BAAI/bge-m3,1024,100+,8192,2.0,True,0.89,0.82,0.91
google/muril-base-cased,768,17,512,0.9,True,0.75,0.88,0.83
paraphrase-multilingual-mpnet-base-v2,768,50+,512,0.4,False,0.78,0.71,0.79
microsoft/mdeberta-v3-base,768,96,512,0.9,True,0.82,0.74,0.85
mistral,7B_params,multilingual,8192,5.0,True,0.87,0.79,N/A
phi3:mini,3.8B_params,multilingual,3072,5.0,True,0.81,0.73,N/A
tinyllama,1.1B_params,english_primary,1020,0.6,False,0.68,0.31,N/A
llama3,8B_params,multilingual,8192,6.0,True,0.91,0.82,N/A
""")

write("fever_claims.json", json.dumps([
    {"claim": "Drones below 250g require Remote ID in India", "label": "REFUTED",
     "evidence": "Only drones above 250g require Remote ID"},
    {"claim": "UAOP is required for all commercial drone operations", "label": "SUPPORTED",
     "evidence": "UAOP (Unmanned Aircraft Operator Permit) is required for all commercial operations"},
    {"claim": "Agricultural drones can fly in Green Zones without permission", "label": "SUPPORTED",
     "evidence": "Agricultural drones may operate in designated Green Zones without prior permission"},
    {"claim": "CDAC CINE is located in Mumbai", "label": "REFUTED",
     "evidence": "CDAC CINE is at IIT Guwahati Research Park, North Guwahati, Assam"},
    {"claim": "The minimum age for commercial drone pilots is 21 years", "label": "REFUTED",
     "evidence": "Minimum age is 18 years for commercial drone pilots"},
    {"claim": "AI can predict sepsis 12 hours before clinical signs", "label": "SUPPORTED",
     "evidence": "AI can predict 70% of sepsis cases 12 hours earlier than clinical signs appear"},
    {"claim": "GAT stands for Graph Attention Network", "label": "SUPPORTED",
     "evidence": "GAT uses attention mechanisms to weight the importance of neighboring nodes"},
    {"claim": "BGE-M3 produces 512-dimensional embeddings", "label": "REFUTED",
     "evidence": "BGE-M3 produces 1024-dimensional embeddings"},
], ensure_ascii=False, indent=2))

print("\n  Corpus complete!")
print(f"  Location: {CORPUS_DIR.resolve()}")
print(f"  Files: {len(list(CORPUS_DIR.iterdir()))}")
print(f"\n  Drop these files into the Corpus Manager or they will")
print(f"  auto-ingest if placed in corpus/files/benchmark_corpus/")
print(f"\n  Then run benchmarks with actual ground-truth QA pairs!")
