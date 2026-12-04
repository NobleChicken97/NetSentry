"""
Single entry point to launch the India Fake News Detection Platform.

Usage:
  python run.py                  # API only (demo mode)
  python run.py --with-pipeline  # API + background pipeline polling
  python run.py --seed-demo      # Pre-seed demo stories then start API

The API starts in degraded mode if Postgres/Redis are unavailable —
in-memory store + no cache, but fully functional for live demos.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
from datetime import datetime, timezone

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

DEMO_STORIES = [
    {
        "title": "BREAKING!!! PM Modi announces FREE LAPTOPS for ALL students!!!",
        "content": "URGENT: A viral WhatsApp forward claims PM Modi announced a scheme to distribute free laptops to all college students!! SHARE THIS NOW before government deletes it!!!",
        "language": "en",
        "source_key": "unverified_twitter",
        "source_name": "WhatsApp Forward",
        "source_credibility": 0.15,
        "source_tier": 3,
        "label": "fake",
    },
    {
        "title": "Supreme Court upholds electoral bonds judgment",
        "content": "The Supreme Court of India has upheld its earlier judgment striking down the electoral bonds scheme as unconstitutional. The Hindu and NDTV confirmed the ruling.",
        "language": "en",
        "source_key": "the_hindu",
        "source_name": "The Hindu",
        "source_credibility": 0.92,
        "source_tier": 1,
        "label": "real",
    },
    {
        "title": "चुनाव में EVM हैक होने का वीडियो वायरल — AltNews ने किया फैक्ट चेक",
        "content": "सोशल मीडिया पर एक वीडियो वायरल हो रहा है जिसमें दावा किया जा रहा है कि EVM मशीनों को हैक किया जा सकता है। AltNews ने जांच कर इस दावे को पूरी तरह गलत और फर्जी बताया है।",
        "language": "hi",
        "source_key": "altnews_en",
        "source_name": "AltNews",
        "source_credibility": 0.97,
        "source_tier": 0,
        "label": "fake",
    },
    {
        "title": "வெள்ளத்தில் சிக்கிய மக்கள் மீட்பு - சென்னை",
        "content": "சென்னையில் கனமழை காரணமாக வெள்ளம் ஏற்பட்டுள்ளது. பல பகுதிகளில் மக்கள் சிக்கியுள்ளனர். இந்த செய்தி உறுதிப்படுத்தப்படவில்லை.",
        "language": "ta",
        "source_key": "thinanthi",
        "source_name": "Thinanthi",
        "source_credibility": 0.60,
        "source_tier": 2,
        "label": None,
    },
    {
        "title": "Vaccine contains 5G microchip — BOOM Live debunks viral hoax",
        "content": "A widely shared message on WhatsApp falsely claims COVID-19 vaccines contain 5G microchips that track citizens. BOOM Live has investigated and debunked this as completely fabricated misinformation.",
        "language": "en",
        "source_key": "boom_en",
        "source_name": "BOOM Live",
        "source_credibility": 0.96,
        "source_tier": 0,
        "label": "fake",
    },
    {
        "title": "বাংলাদেশ সীমান্তে উত্তেজনা বৃদ্ধি — সত্যতা যাচাই হয়নি",
        "content": "বাংলাদেশ সীমান্তে উত্তেজনা বাড়ছে বলে সোশ্যাল মিডিয়ায় দাবি করা হচ্ছে। তবে কোনো বিশ্বাসযোগ্য সংবাদ সংস্থা এই খবর নিশ্চিত করেনি।",
        "language": "bn",
        "source_key": "unknown_fb_page",
        "source_name": "Unknown FB Page",
        "source_credibility": 0.20,
        "source_tier": 3,
        "label": None,
    },
    {
        "title": "RBI announces demonetisation of 2000 rupee notes — FALSE",
        "content": "Vishvas News investigation: A viral claim says RBI announced immediate demonetisation of 2000 rupee notes. This is false — RBI only announced withdrawal from circulation, not demonetisation. Notes remain legal tender.",
        "language": "en",
        "source_key": "vishvas_en",
        "source_name": "Vishvas News",
        "source_credibility": 0.93,
        "source_tier": 0,
        "label": "fake",
    },
    {
        "title": "ISRO successfully launches Chandrayaan-4 mission",
        "content": "The Indian Space Research Organisation successfully launched the Chandrayaan-4 lunar mission from Sriharikota. NDTV and ANI confirmed the launch was nominal.",
        "language": "en",
        "source_key": "ndtv",
        "source_name": "NDTV",
        "source_credibility": 0.82,
        "source_tier": 1,
        "label": "real",
    },
    {
        "title": "AltNews debunks viral video claiming EVMs transported in private cars",
        "content": "AltNews fact-checked a viral clip allegedly showing EVMs moved in private vehicles and found it shows sealed ballot boxes from a 2019 training exercise.",
        "language": "en",
        "source_key": "altnews_en",
        "source_name": "AltNews",
        "source_credibility": 0.95,
        "source_tier": 0,
        "label": "fake",
    },
    {
        "title": "RBI keeps repo rate unchanged, cites stable inflation outlook",
        "content": "The Reserve Bank of India held the repo rate steady while projecting inflation within its tolerance band. The Hindu and PTI reported the full policy statement.",
        "language": "en",
        "source_key": "the_hindu",
        "source_name": "The Hindu",
        "source_credibility": 0.92,
        "source_tier": 1,
        "label": "real",
    },
    {
        "title": "SHOCKING!!! Drinking cow urine cures all cancers, doctors hiding truth!!!",
        "content": "Forwarded many times: claim that a miracle cure is being suppressed. No clinical evidence exists; oncologists and Factly rate this false.",
        "language": "en",
        "source_key": "unverified_twitter",
        "source_name": "Unverified Twitter",
        "source_credibility": 0.30,
        "source_tier": 3,
        "label": "fake",
    },
    {
        "title": "Cyclone Remal makes landfall over coastal West Bengal",
        "content": "IMD confirmed landfall with sustained winds near 110 kmph. Anandabazar Patrika and PTI are tracking evacuation and relief updates.",
        "language": "en",
        "source_key": "the_hindu",
        "source_name": "The Hindu",
        "source_credibility": 0.92,
        "source_tier": 1,
        "label": "real",
    },
    {
        "title": "NASA confirms alien city discovered on the Moon, images leaked",
        "content": "Viral posts claim leaked NASA photos show a lunar city. The images are digital art from 2021; no space agency has made such an announcement.",
        "language": "en",
        "source_key": "unknown_fb_page",
        "source_name": "Unknown FB Page",
        "source_credibility": 0.20,
        "source_tier": 3,
        "label": "fake",
    },
    {
        "title": "BOOM fact-check: old Delhi riots photo recirculated as recent violence",
        "content": "BOOM traced a viral photo claimed as fresh communal violence to 2020 Delhi riots coverage, urging users to reverse-image-search before sharing.",
        "language": "en",
        "source_key": "boom_en",
        "source_name": "BOOM Live",
        "source_credibility": 0.94,
        "source_tier": 0,
        "label": "fake",
    },
    {
        "title": "Sensex crosses 82,000 for the first time on strong earnings",
        "content": "Benchmark indices hit record highs as banking and IT stocks rallied. India Today and Hindu BusinessLine reported intraday milestones.",
        "language": "en",
        "source_key": "the_hindu",
        "source_name": "The Hindu",
        "source_credibility": 0.92,
        "source_tier": 1,
        "label": "real",
    },
    {
        "title": "WhatsApp forward: government giving Rs 50,000 to every woman, apply now",
        "content": "A viral message links to a fake application form harvesting bank details. PIB Fact Check flagged the scheme as non-existent.",
        "language": "en",
        "source_key": "unverified_twitter",
        "source_name": "Unverified Twitter",
        "source_credibility": 0.30,
        "source_tier": 3,
        "label": "fake",
    },
    {
        "title": "Factly: no, the viral 'new traffic fines' list is from 2019",
        "content": "Factly verified that a widely shared list of steep traffic penalties is the 2019 Motor Vehicles Amendment schedule, not a new notification.",
        "language": "en",
        "source_key": "factly_en",
        "source_name": "Factly",
        "source_credibility": 0.93,
        "source_tier": 0,
        "label": "fake",
    },
    {
        "title": "Monsoon session of Parliament to begin next month, dates announced",
        "content": "The parliamentary affairs ministry announced the session schedule. PTI and Indian Express published the full calendar of sittings.",
        "language": "en",
        "source_key": "the_hindu",
        "source_name": "The Hindu",
        "source_credibility": 0.92,
        "source_tier": 1,
        "label": None,
    },
    {
        "title": "Vishvas News: viral 'chip in 500 rupee note' video is a fabrication",
        "content": "Vishvas News examined the claim of a nano-GPS chip in currency notes and found the video uses a morphed chip image over a real note.",
        "language": "en",
        "source_key": "vishvas_en",
        "source_name": "Vishvas News",
        "source_credibility": 0.93,
        "source_tier": 0,
        "label": "fake",
    },
    {
        "title": "Chennai Metro Phase 2 stretch opens for passenger trial runs",
        "content": "Trial runs began on the new corridor with officials onboard. Thinanthi and The Hindu report revenue service expected after safety clearance.",
        "language": "en",
        "source_key": "thinanthi",
        "source_name": "Dinathanthi",
        "source_credibility": 0.70,
        "source_tier": 2,
        "label": "real",
    },
    {
        "title": "Celebrity death hoax: actor is alive, viral obituary is fake",
        "content": "A viral obituary graphic for a film actor is fabricated; the actor's team and family confirmed he is alive and well.",
        "language": "en",
        "source_key": "unknown_fb_page",
        "source_name": "Unknown FB Page",
        "source_credibility": 0.20,
        "source_tier": 3,
        "label": "fake",
    },
    {
        "title": "दिल्ली में मुफ्त बिजली योजना बंद होने का दावा झूठा",
        "content": "सोशल मीडिया पर वायरल दावा कि दिल्ली की मुफ्त बिजली योजना बंद हो गई है, गलत है। सरकार ने ऐसी कोई घोषणा नहीं की है।",
        "language": "hi",
        "source_key": "vishvas_hi",
        "source_name": "Vishvas News Hindi",
        "source_credibility": 0.93,
        "source_tier": 0,
        "label": "fake",
    },
    {
        "title": "भारत ने चंद्रयान-4 का सफल प्रक्षेपण किया",
        "content": "इसरो ने श्रीहरिकोटा से चंद्रयान-4 का सफल प्रक्षेपण किया। पीटीआई और दूरदर्शन ने प्रक्षेपण की पुष्टि की है।",
        "language": "hi",
        "source_key": "the_hindu",
        "source_name": "The Hindu",
        "source_credibility": 0.92,
        "source_tier": 1,
        "label": "real",
    },
    {
        "title": "वायरल: नोटों में चिप लगी है, सरकार ट्रैक कर रही है",
        "content": "व्हाट्सऐप पर वायरल दावा कि नोटों में नैनो चिप लगी है, पूरी तरह फर्जी है। आरबीआई पहले ही इसका खंडन कर चुका है।",
        "language": "hi",
        "source_key": "unverified_twitter",
        "source_name": "Unverified Twitter",
        "source_credibility": 0.30,
        "source_tier": 3,
        "label": "fake",
    },
    {
        "title": "यूपी बोर्ड परीक्षा की तारीखों का ऐलान",
        "content": "उत्तर प्रदेश माध्यमिक शिक्षा परिषद ने हाईस्कूल और इंटरमीडिएट परीक्षाओं का कार्यक्रम जारी किया। अमर उजाला ने पूरी डेटशीट प्रकाशित की।",
        "language": "hi",
        "source_key": "amar_ujala",
        "source_name": "Amar Ujala",
        "source_credibility": 0.72,
        "source_tier": 2,
        "label": "real",
    },
    {
        "title": "कुंभ में भगदड़ की पुरानी तस्वीर हालिया बताकर वायरल",
        "content": "ऑल्टन्यूज़ की पड़ताल में सामने आया कि कुंभ भगदड़ की बताकर शेयर हो रही तस्वीर कई साल पुरानी है।",
        "language": "hi",
        "source_key": "altnews_hi",
        "source_name": "AltNews Hindi",
        "source_credibility": 0.95,
        "source_tier": 0,
        "label": "fake",
    },
    {
        "title": "रेलवे ने तत्काल टिकट नियमों में बदलाव किया",
        "content": "रेलवे ने तत्काल टिकट बुकिंग के समय में बदलाव की घोषणा की है। दैनिक भास्कर ने नए नियमों की पूरी जानकारी दी है।",
        "language": "hi",
        "source_key": "dainik_bhaskar",
        "source_name": "Dainik Bhaskar",
        "source_credibility": 0.75,
        "source_tier": 2,
        "label": None,
    },
    {
        "title": "चांद पर तिरंगा फहराने का वीडियो असली नहीं",
        "content": "वायरल वीडियो में चांद पर झंडा फहराने का दृश्य एनीमेशन है। इसरो ने ऐसी किसी घटना की पुष्टि नहीं की है।",
        "language": "hi",
        "source_key": "vishvas_hi",
        "source_name": "Vishvas News Hindi",
        "source_credibility": 0.93,
        "source_tier": 0,
        "label": "fake",
    },
    {
        "title": "मॉनसून सत्र में पेश होगा नया शिक्षा विधेयक",
        "content": "सूत्रों के मुताबिक संसद के मॉनसून सत्र में शिक्षा सुधार विधेयक पेश हो सकता है। आधिकारिक घोषणा अभी बाकी है।",
        "language": "hi",
        "source_key": "unknown_fb_page",
        "source_name": "Unknown FB Page",
        "source_credibility": 0.20,
        "source_tier": 3,
        "label": None,
    },
    {
        "title": "ভুয়ো: পদ্মা সেতুতে ফাটল, যান চলাচল বন্ধ",
        "content": "ভাইরাল দাবি অনুযায়ী পদ্মা সেতুতে ফাটল দেখা দিয়েছে। কর্তৃপক্ষ জানিয়েছে সেতু সম্পূর্ণ নিরাপদ ও যান চলাচল স্বাভাবিক।",
        "language": "bn",
        "source_key": "boom_bn",
        "source_name": "BOOM Bangla",
        "source_credibility": 0.94,
        "source_tier": 0,
        "label": "fake",
    },
    {
        "title": "কলকাতা মেট্রোর নতুন রুটে ট্রায়াল রান শুরু",
        "content": "কলকাতা মেট্রোর নতুন করিডরে ট্রায়াল রান শুরু হয়েছে। আনন্দবাজার পত্রিকা বিস্তারিত প্রতিবেদন প্রকাশ করেছে।",
        "language": "bn",
        "source_key": "anandabazar",
        "source_name": "Anandabazar Patrika",
        "source_credibility": 0.74,
        "source_tier": 2,
        "label": "real",
    },
    {
        "title": "ভাইরাল: মোবাইল টাওয়ার থেকে করোনা ছড়াচ্ছে",
        "content": "দাবি করা হচ্ছে মোবাইল টাওয়ারের রেডিয়েশন থেকে ভাইরাস ছড়ায়। চিকিৎসক ও তথ্য-যাচাইকারীরা একে ভিত্তিহীন বলেছেন।",
        "language": "bn",
        "source_key": "unknown_fb_page",
        "source_name": "Unknown FB Page",
        "source_credibility": 0.20,
        "source_tier": 3,
        "label": "fake",
    },
    {
        "title": "சென்னையில் புதிய மெட்ரோ வழித்தடம் திறப்பு",
        "content": "சென்னை மெட்ரோ இரண்டாம் கட்ட புதிய வழித்தடத்தில் சோதனை ஓட்டம் தொடங்கியது. தினத்தந்தி விரிவான செய்தி வெளியிட்டுள்ளது.",
        "language": "ta",
        "source_key": "thinanthi",
        "source_name": "Dinathanthi",
        "source_credibility": 0.70,
        "source_tier": 2,
        "label": "real",
    },
    {
        "title": "வைரல்: கொரோனா தடுப்பூசியில் மைக்ரோசிப் உள்ளது",
        "content": "தடுப்பூசியில் மைக்ரோசிப் இருப்பதாக பரவும் தகவல் பொய். மருத்துவ நிபுணர்கள் இதை மறுத்துள்ளனர்.",
        "language": "ta",
        "source_key": "boom_en",
        "source_name": "BOOM Live",
        "source_credibility": 0.94,
        "source_tier": 0,
        "label": "fake",
    },
    {
        "title": "தமிழகத்தில் புதிய தொழிற்பூங்கா அறிவிப்பு",
        "content": "தமிழக அரசு புதிய தொழிற்பூங்கா அமைக்கப்படும் என அறிவித்துள்ளதாக தகவல். அதிகாரப்பூர்வ அறிவிப்பு எதிர்பார்க்கப்படுகிறது.",
        "language": "ta",
        "source_key": "thinanthi",
        "source_name": "Dinathanthi",
        "source_credibility": 0.70,
        "source_tier": 2,
        "label": None,
    },
    {
        "title": "హైదరాబాద్ మెట్రో కొత్త మార్గంలో ట్రయల్ రన్",
        "content": "హైదరాబాద్ మెట్రో కొత్త కారిడార్‌లో ట్రయల్ రన్ ప్రారంభమైంది. ఈనాడు పూర్తి వివరాలు ప్రచురించింది.",
        "language": "te",
        "source_key": "eenadu",
        "source_name": "Eenadu",
        "source_credibility": 0.73,
        "source_tier": 2,
        "label": "real",
    },
    {
        "title": "వైరల్: వ్యాక్సిన్ వేసుకుంటే రెండేళ్లలో మరణం",
        "content": "వ్యాక్సిన్‌పై వైరల్ అవుతున్న భయాందోళన కలిగించే దావా అబద్ధం. వైద్య నిపుణులు దీనిని ఖండించారు.",
        "language": "te",
        "source_key": "factly_te",
        "source_name": "Factly Telugu",
        "source_credibility": 0.93,
        "source_tier": 0,
        "label": "fake",
    },
    {
        "title": "ఏపీలో కొత్త రాజధాని ప్రకటనపై ఊహాగానాలు",
        "content": "రాజధాని అంశంపై సోషల్ మీడియాలో పలు ఊహాగానాలు చక్కర్లు కొడుతున్నాయి. అధికారిక ప్రకటన వెలువడాల్సి ఉంది.",
        "language": "te",
        "source_key": "unknown_fb_page",
        "source_name": "Unknown FB Page",
        "source_credibility": 0.20,
        "source_tier": 3,
        "label": None,
    },
    {
        "title": "ఫ్యాక్ట్ చెక్: పాత వరద ఫోటో తాజాదిగా వైరల్",
        "content": "తాజా వరదగా షేర్ అవుతున్న ఫోటో చాలా ఏళ్ల క్రితందని ఫ్యాక్ట్ చెక్‌లో తేలింది.",
        "language": "te",
        "source_key": "factly_te",
        "source_name": "Factly Telugu",
        "source_credibility": 0.93,
        "source_tier": 0,
        "label": "fake",
    },
    {
        "title": "मुंबई मेट्रोच्या नव्या मार्गावर चाचणी धाव",
        "content": "मुंबई मेट्रोच्या नव्या कॉरिडॉरवर चाचणी धाव सुरू झाली. लोकसत्ता ने सविस्तर वृत्त दिले आहे.",
        "language": "mr",
        "source_key": "loksatta",
        "source_name": "Loksatta",
        "source_credibility": 0.71,
        "source_tier": 2,
        "label": "real",
    },
    {
        "title": "व्हायरल: लसीमुळे वंध्यत्व येते, दावा खोटा",
        "content": "लसीबाबत व्हायरल होणारा दावा वैद्यकीय तज्ज्ञांनी फेटाळला आहे. कोणताही शास्त्रीय पुरावा नाही.",
        "language": "mr",
        "source_key": "factcrescendo_mr",
        "source_name": "Fact Crescendo Marathi",
        "source_credibility": 0.92,
        "source_tier": 0,
        "label": "fake",
    },
    {
        "title": "राज्यात नव्या औद्योगिक धोरणाची घोषणा अपेक्षित",
        "content": "राज्य सरकार नवे औद्योगिक धोरण जाहीर करण्याची शक्यता आहे. अधिकृत घोषणा अद्याप झालेली नाही.",
        "language": "mr",
        "source_key": "loksatta",
        "source_name": "Loksatta",
        "source_credibility": 0.71,
        "source_tier": 2,
        "label": None,
    },
    {
        "title": "जुना व्हिडिओ नवी घटना म्हणून व्हायरल",
        "content": "तपासणीत समोर आले की व्हायरल व्हिडिओ अनेक वर्षांपूर्वीचा आहे, ताज्या घटनेशी संबंध नाही.",
        "language": "mr",
        "source_key": "factcrescendo_mr",
        "source_name": "Fact Crescendo Marathi",
        "source_credibility": 0.92,
        "source_tier": 0,
        "label": "fake",
    },
    {
        "title": "અમદાવાદ મેટ્રોના નવા રૂટ પર ટ્રાયલ રન",
        "content": "અમદાવાદ મેટ્રોના નવા કોરિડોર પર ટ્રાયલ રન શરૂ થઈ. દિવ્ય ભાસ્કરે વિગતવાર અહેવાલ આપ્યો.",
        "language": "gu",
        "source_key": "divya_bhaskar",
        "source_name": "Divya Bhaskar",
        "source_credibility": 0.72,
        "source_tier": 2,
        "label": "real",
    },
    {
        "title": "વાયરલ: ચૂંટણી પહેલા મફત સોનું મળશે",
        "content": "સોનું મફત મળવાનો વાયરલ દાવો તદ્દન ખોટો છે. આવી કોઈ સરકારી યોજના નથી.",
        "language": "gu",
        "source_key": "unknown_fb_page",
        "source_name": "Unknown FB Page",
        "source_credibility": 0.20,
        "source_tier": 3,
        "label": "fake",
    },
    {
        "title": "રાજ્યમાં નવી શિક્ષણ નીતિની જાહેરાત સંભવિત",
        "content": "નવી શિક્ષણ નીતિ અંગે સોશિયલ મીડિયામાં અટકળો ચાલી રહી છે. સત્તાવાર જાહેરાત બાકી છે.",
        "language": "gu",
        "source_key": "divya_bhaskar",
        "source_name": "Divya Bhaskar",
        "source_credibility": 0.72,
        "source_tier": 2,
        "label": None,
    },
    {
        "title": "ਪੰਜਾਬ ਵਿੱਚ ਨਵੀਂ ਸਿਹਤ ਯੋਜਨਾ ਦਾ ਐਲਾਨ",
        "content": "ਸਿਹਤ ਯੋਜਨਾ ਬਾਰੇ ਸੋਸ਼ਲ ਮੀਡੀਆ 'ਤੇ ਕਈ ਦਾਅਵੇ ਵਾਇਰਲ ਹਨ। ਅਧਿਕਾਰਤ ਪੁਸ਼ਟੀ ਅਜੇ ਬਾਕੀ ਹੈ।",
        "language": "pa",
        "source_key": "tribune",
        "source_name": "The Tribune",
        "source_credibility": 0.74,
        "source_tier": 2,
        "label": None,
    },
    {
        "title": "ਵਾਇਰਲ: ਟੀਕੇ ਵਿੱਚ ਚਿੱਪ ਹੈ, ਦਾਅਵਾ ਝੂਠਾ",
        "content": "ਟੀਕੇ ਵਿੱਚ ਮਾਈਕ੍ਰੋਚਿੱਪ ਹੋਣ ਦਾ ਵਾਇਰਲ ਦਾਅਵਾ ਬੇਬੁਨਿਆਦ ਹੈ। ਮਾਹਿਰਾਂ ਨੇ ਇਸ ਦਾ ਖੰਡਨ ਕੀਤਾ ਹੈ।",
        "language": "pa",
        "source_key": "boom_en",
        "source_name": "BOOM Live",
        "source_credibility": 0.94,
        "source_tier": 0,
        "label": "fake",
    },
    {
        "title": "ਅੰਮ੍ਰਿਤਸਰ ਵਿੱਚ ਨਵੇਂ ਫਲਾਈਓਵਰ ਦਾ ਉਦਘਾਟਨ",
        "content": "ਅੰਮ੍ਰਿਤਸਰ ਵਿੱਚ ਨਵੇਂ ਫਲਾਈਓਵਰ ਦਾ ਉਦਘਾਟਨ ਹੋਇਆ। ਟ੍ਰਿਬਿਊਨ ਨੇ ਪੂਰੀ ਰਿਪੋਰਟ ਪ੍ਰਕਾਸ਼ਿਤ ਕੀਤੀ।",
        "language": "pa",
        "source_key": "tribune",
        "source_name": "The Tribune",
        "source_credibility": 0.74,
        "source_tier": 2,
        "label": "real",
    },
    {
        "title": "इसरो का गगनयान मिशन अंतिम चरण में",
        "content": "इसरो के मानव अंतरिक्ष मिशन गगनयान की तैयारियां अंतिम चरण में हैं। अंतरिक्ष एजेंसी ने प्रगति रिपोर्ट जारी की है।",
        "language": "hi",
        "source_key": "the_hindu",
        "source_name": "The Hindu",
        "source_credibility": 0.92,
        "source_tier": 1,
        "label": "real",
    },
]


async def seed_demo_stories():
    """Pre-seed in-memory store with representative demo stories."""
    from pipeline import process_item
    from sources.fetcher import NewsItem
    import hashlib

    logger.info("Seeding %d demo stories...", len(DEMO_STORIES))
    for i, story in enumerate(DEMO_STORIES):
        item_id = hashlib.sha256(f"demo:{story['title']}".encode()).hexdigest()[:16]
        item = NewsItem(
            id=item_id,
            title=story["title"],
            content=story["content"],
            url=f"https://demo.example.com/{item_id}",
            source_key=story["source_key"],
            source_name=story["source_name"],
            source_credibility=story["source_credibility"],
            source_tier=story["source_tier"],
            published_at=datetime.now(timezone.utc),
            language=story["language"],
            label=story.get("label"),
        )
        try:
            result = await process_item(item)
            logger.info(
                "  [%d/%d] %s → %s (%.2f)",
                i + 1, len(DEMO_STORIES), story["title"][:50], result.label, result.final_score,
            )
        except Exception as exc:
            logger.warning("  [%d/%d] Failed: %s", i + 1, len(DEMO_STORIES), exc)

    logger.info("Demo seeding complete.")


def main():
    parser = argparse.ArgumentParser(description="India Fake News Detection Platform")
    parser.add_argument("--host", default="0.0.0.0", help="API host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="API port (default: 8000)")
    parser.add_argument("--with-pipeline", action="store_true", help="Run background pipeline polling")
    parser.add_argument("--seed-demo", action="store_true", help="Pre-seed demo stories at startup")
    args = parser.parse_args()

    if not os.getenv("API_MASTER_KEY"):
        os.environ["API_MASTER_KEY"] = "demo-key-2026"
        logger.warning("API_MASTER_KEY not set — using default 'demo-key-2026'")

    import uvicorn
    from api.main import app

    original_lifespan = app.router.lifespan_context

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def extended_lifespan(app_instance):
        async with original_lifespan(app_instance):
            if args.seed_demo:
                await seed_demo_stories()

            if args.with_pipeline:
                from pipeline import run_pipeline
                _pipeline_task = asyncio.create_task(run_pipeline())
                logger.info("Background pipeline started")

            yield

    app.router.lifespan_context = extended_lifespan

    print("\n  India Fake News Detection Platform")
    print(f"  API:       http://localhost:{args.port}")
    print(f"  Docs:      http://localhost:{args.port}/docs")
    print(f"  Dashboard: http://localhost:{args.port}/monitoring")
    print(f"  API Key:   {os.environ.get('API_MASTER_KEY', 'not set')}")
    print()

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
