# Solstice क्विकस्टार्ट

[Solstice 62M](https://huggingface.co/ThalisAI/solstice-62m-pixel-art) 62M पैरामीटर वाला फ्लो transformer है, जो पारदर्शिता के साथ 32x32 पिक्सेल आर्ट स्प्राइट बनाता है। यह बिना VAE के सीधे RGBA पिक्सेल पर काम करता है और T5Gemma 2B टेक्स्ट एनकोडर से प्रॉम्प्ट पढ़ता है। SimpleTuner इसके लिए मानक LoRA प्रशिक्षित करता है।

## आवश्यकताएँ

- सीमित पहुँच वाली रिपॉज़िटरी [`google/t5gemma-2b-2b-ul2`](https://huggingface.co/google/t5gemma-2b-2b-ul2) की पहुँच। पहले इसकी शर्तें स्वीकार करें, फिर `hf auth login` चलाएँ।
- कैप्शन कैश होते समय टेक्स्ट एनकोडर के लिए लगभग 5 GB VRAM। प्रशिक्षण से पहले इसे अनलोड कर दिया जाता है।

## प्रशिक्षण शुरू करें

यह उदाहरण सार्वजनिक स्प्राइट डेटासेट पर सुनहरी शैली प्रशिक्षित करता है:

```bash
simpletuner train example=solstice/62m/default/peft-lora
```

## आपका अपना डेटासेट

32x32 की छवियाँ उपयोग करें। पारदर्शी पृष्ठभूमि बनाए रखें: आधे से अधिक अल्फ़ा वाले पिक्सेल अपारदर्शी माने जाते हैं। बड़ी छवियों का आकार बदला जाता है, जिससे पिक्सेल आर्ट धुंधला होता है, इसलिए उन्हें पहले स्प्राइट के लिए बने तरीके से छोटा करें। ट्रिगर शब्द के लिए, हर कैप्शन की शुरुआत उसी से करें।

```json
[
  {
    "id": "my-sprites",
    "type": "local",
    "instance_data_dir": "/datasets/my-sprites",
    "caption_strategy": "textfile",
    "crop": false,
    "resolution": 32,
    "resolution_type": "pixel",
    "minimum_image_size": 32
  },
  {
    "id": "text-embeds",
    "type": "local",
    "dataset_type": "text_embeds",
    "default": true,
    "cache_dir": "cache/text/solstice"
  }
]
```

कैप्शन और सत्यापन प्रॉम्प्ट में `pixel art, 32px, ` उपसर्ग अपने आप जुड़ता है, क्योंकि मॉडल इसी के साथ प्रशिक्षित हुआ था। इसे स्वयं न जोड़ें। टेक्स्ट 64 टोकन पर काटा जाता है।

## व्यवहार

- LoRA transformer ब्लॉक की सभी attention और feed-forward परतों को कवर करता है। कम परतें प्रशिक्षित करने के लिए `peft_lora_target_modules` सेट करें।
- बेस मॉडल के प्रशिक्षण की तरह, हर बैच का आधा हिस्सा self-conditioning का उपयोग करता है, और loss पारदर्शी पृष्ठभूमि की तुलना में स्प्राइट की रूपरेखा को अधिक महत्व देता है।
- Gradient checkpointing बंद है, क्योंकि मॉडल इतना छोटा है कि इसकी ज़रूरत नहीं।
- सत्यापन Heun विधि का उपयोग करता है। 30 चरण और 4 का guidance बेस मॉडल की संदर्भ सेटिंग से मेल खाते हैं। `disable_benchmark` को `true` पर सेट करें: बेस मॉडल से तुलना के लेबल इतनी छोटी छवियों को ढक देते हैं।
- प्रशिक्षण केवल T5Gemma टेक्स्ट एनकोडर का उपयोग करता है। छोटे [Solstice Prism](https://huggingface.co/ThalisAI/solstice-prism-60m-t5gemma2b) टेक्स्ट एनकोडर के साथ नाम वाले पात्रों और कुछ शैलियों के LoRA कमज़ोर या बेअसर हो सकते हैं। इससे बचने के लिए Solstice रिपॉज़िटरी का ट्रेनर एनकोडर को मिलाकर उपयोग करता है।

## आउटपुट

`pytorch_lora_weights.safetensors` Solstice के अपने LoRA फ़ॉर्मैट में है: `<module>.A` और `<module>.B` टेंसर, और मेटाडेटा में rank और alpha। यह Solstice रिपॉज़िटरी की स्क्रिप्ट और `init_lora` के साथ काम करता है।
