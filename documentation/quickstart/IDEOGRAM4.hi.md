# Ideogram 4.6 Dev क्विकस्टार्ट

`model_family=ideogram` डिफ़ॉल्ट रूप से Ideogram 4.6 Dev इस्तेमाल करता है। मॉडल लोड होता है या नहीं, यह देखने के लिए साथ दिया गया टेक्स्ट-टू-इमेज LoRA उदाहरण चलाएँ। अगर किसी खास एडिट की ट्रेनिंग करनी है, तो नीचे दिए गए इमेज-पेयर के उदाहरण से शुरुआत करें। चेकपॉइंट एक ही है, लेकिन दोनों कामों में कैप्शन और वैलिडेशन इनपुट अलग हैं।

## 1. चेकपॉइंट चुनें

| फ़्लेवर | प्रकाशित वेट | साथ दिए गए LoRA प्रीसेट |
| --- | --- | --- |
| `4.6` | [BF16](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) | `default`, `48g`, `80g` |
| `4.6-fp8` | [FP8](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8) | `24g`, `32g` |
| `4.6-nf4` | [NF4](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-nf4) | शुरुआती प्रीसेट कॉपी करके फ़्लेवर बदलें |

अपने डिवाइस के लिए [इंस्टॉलेशन गाइड](../INSTALL.hi.md) देखें। Hugging Face पर चुने गए फ़्लेवर का एक्सेस लें और जिस मशीन पर वेट डाउनलोड होंगे, वहाँ `hf auth login` चलाएँ।

- प्रकाशित वेट के लिए `base_model_precision=no_change` और ट्रेनिंग के लिए `mixed_precision=bf16` रखें। FP8 या NF4 वेट को दोबारा क्वांटाइज़ करने की ज़रूरत नहीं है।
- BF16 ट्रांसफ़ॉर्मर के वेट अकेले लगभग 18 GiB लेते हैं। एक्टिवेशन, टेक्स्ट एन्कोडर, VAE, असिस्टेंट अडैप्टर और वैलिडेशन के लिए अलग से मेमोरी चाहिए। बैच साइज़ 1 और ग्रेडिएंट चेकपॉइंटिंग से शुरू करें। VRAM वाले प्रीसेट शुरुआती विकल्प हैं, मापी हुई न्यूनतम ज़रूरतें नहीं।
- CUDA पर कम मेमोरी हो तो पहले नेटिव FP8 और फिर NF4 आज़माएँ। SimpleTuner के NF4 लोडर को CUDA और bitsandbytes चाहिए। Apple Silicon पर BF16 से शुरू करें। MPS लोड करते समय FP8 को डीक्वांटाइज़ करता है, इसलिए वहाँ CUDA जैसी मेमोरी बचत नहीं होगी।
- ज़्यादा रेफ़रेंस से सीक्वेंस लंबा होता है। पहले हर एडिट के लिए एक रेफ़रेंस और 1024 स्केल से शुरू करें। VAE और टेक्स्ट एम्बेडिंग के कैश के लिए डिस्क पर जगह रखें।

## 2. काम करने वाली LoRA कॉन्फ़िग से शुरू करें

**WebUI।** `simpletuner server` चलाएँ, `http://localhost:8001` खोलें और Ideogram 4.6 PEFT LoRA उदाहरण से एक एनवायरनमेंट बनाएँ। अपने डिवाइस के हिसाब से फ़्लेवर चुनें। एडिट के लिए उसी एनवायरनमेंट में डेमो डेटासेट बदलें और वैलिडेशन सेट करें।

**कमांड लाइन।** चेकआउट से BF16 स्टार्टर और उसका साझा डेटालोडर कॉपी करें। यह डेमो Domokun पर ट्रेन करता है और वैलिडेशन इमेज भी बनाता है।

बाकी प्रीसेट देखने के लिए `simpletuner examples list` चलाएँ। अगर `config/config.json` पहले से है, तो कॉपी करने से पहले उसे सहेज लें।

```bash
mkdir -p config/examples/_shared
cp simpletuner/examples/ideogram/4.6/default/peft-lora/config.json config/config.json
cp simpletuner/examples/_shared/multidatabackend-ideogram46-dreambooth-1024px.json config/examples/_shared/
simpletuner train
```

उदाहरणों में `model_type=lora`, `lora_type=standard`, रैंक 32 और `lora_format=comfyui` हैं। यह फ़ॉर्मैट तीनों 4.6 फ़्लेवर के लिए ComfyUI की फ़्यूज़्ड वेट कुंजियाँ लिखता है। स्टैंडर्ड PEFT LoRA में [Ostris का फ़्रीज़ किया हुआ ट्रेनिंग असिस्टेंट](https://huggingface.co/ostris/ideogram_4_training_adapter/blob/main/ideogram46_training_adapter_v1.safetensors) डिफ़ॉल्ट रूप से लोड होता है। वैलिडेशन में वह बंद रहता है। उसे छोड़ने के लिए `disable_assistant_lora=true` या अलग अडैप्टर के लिए `assistant_lora_path` सेट करें।

अपने **टेक्स्ट-टू-इमेज** डेटा के लिए डेटालोडर को अपनी इमेजों पर सेट करें और कैप्शन में पूरी तैयार इमेज का वर्णन करें। `ideogram_auto_json=true` साधारण टेक्स्ट को जनरेशन स्कीमा में डालता है। `validation_using_datasets` बंद रखें और कुछ वैलिडेशन प्रॉम्प्ट चुनें जो ट्रेनिंग के विषय या शैली की जाँच कर सकें।

## 3. एडिट के लिए इमेज पेयर बनाएँ

हर पेयर में वह **मूल इमेज** है जो मॉडल देखता है, वह **एडिट की हुई इमेज** है जो उसे बनानी है, और बदलाव बताने वाला एक **निर्देश** है। यहाँ मूल पैकेज `before` में है और सुधारे हुए लेबल की इमेज `after` में। निर्देश मूल इमेज के लिए है, लेकिन उसकी टेक्स्ट फ़ाइल `after` में टार्गेट के बगल में रहती है।

SimpleTuner मूल इमेज को रेफ़रेंस कंडीशनिंग के रूप में एन्कोड करता है और अलग आउटपुट में एडिट किया हुआ टार्गेट बनाना सीखता है। डीनॉइज़िंग मूल इमेज से शुरू नहीं होती और एडिट के बाहर के पिक्सेल लॉक नहीं होते।

```text
label-edits/
├── train/
│   ├── after/
│   │   ├── bottle-001.png
│   │   ├── bottle-001.txt
│   │   ├── bottle-002.png
│   │   └── bottle-002.txt
│   └── before/
│       ├── bottle-001.png
│       └── bottle-002.png
└── validation/
    ├── after/
    │   ├── bottle-051.png
    │   └── bottle-051.txt
    └── before/
        └── bottle-051.png
```

दोनों तरफ़ का रिलेटिव पाथ, फ़ाइल नाम और एक्सटेंशन समान होना चाहिए। `after/bottle-001.png` का जोड़ा `before/bottle-001.png` है, `before/bottle-001.jpg` नहीं। सबफ़ोल्डर हों तो उनकी संरचना भी समान रखें। अगर देखना है कि एडिट नए उत्पाद पर काम करता है या नहीं, तो वैलिडेशन के उत्पाद ट्रेनिंग में न रखें।

### स्ट्रिक्ट या स्वतंत्र रेफ़रेंस चुनें

| मोड | SimpleTuner क्या करता है | कब चुनें |
| --- | --- | --- |
| `reference_strict` | टार्गेट की क्रॉप और ऐस्पेक्ट-बकेट मेटाडेटा रेफ़रेंस पर भी लगाता है | पहले से अलाइन किए हुए रीटच, रंग बदलने, लेबल ठीक करने और रिस्टोरेशन पेयर |
| `reference_loose` | टार्गेट की क्रॉप से स्वतंत्र रूप से रेफ़रेंस तैयार करता है | अलग फ़्रेमिंग वाले विषय, उत्पाद या शैली के रेफ़रेंस |

स्ट्रिक्ट मोड **पहले से अलाइन** इमेजों का अलाइनमेंट बनाए रखता है। वह अलग-अलग कोण से ली गई फ़ोटो को खुद अलाइन नहीं करता। पहली बार समान साइज़ और फ़्रेमिंग रखें, और देखें कि क्रॉप के बाद एडिट वाला हिस्सा दिखाई दे। नीचे का उदाहरण 1024 की स्क्वेयर क्रॉप इस्तेमाल करता है। दूसरे बकेट में रेफ़रेंस की दोनों भुजाएँ **प्रीप्रोसेसिंग के बाद** 32 की गुणज होनी चाहिए। [कंडीशनिंग डेटासेट के फ़ील्ड](../DATALOADER.hi.md#conditioning_type)

### डेटालोडर में पहले और बाद की इमेज जोड़ें

स्टार्टर की LoRA सेटिंग रखें और इस ब्लॉक को `config/config.json` में मिलाएँ। Domokun का `validation_prompt` हटा दें, क्योंकि अब वैलिडेशन निर्देश अलग रखे गए सेट से आएँगे।

```json
{
  "data_backend_config": "config/multidatabackend.json",
  "output_dir": "output/ideogram46-label-edits",
  "ideogram_validation": true,
  "validation_using_datasets": true,
  "eval_dataset_id": "validation-edits",
  "num_eval_images": 4,
  "validation_resolution": "1024x1024",
  "validation_num_inference_steps": 12,
  "validation_seed": 42
}
```

अगला ब्लॉक `config/multidatabackend.json` में सहेजें। `/datasets/label-edits` की जगह अपने डेटा का ऐब्सल्यूट पाथ दें। **टार्गेट** का `conditioning_data` रेफ़रेंस डेटासेट की ID बताता है। **रेफ़रेंस** का `source_dataset_id` वापस टार्गेट की ओर इशारा करता है, ताकि क्रॉप और कैप्शन सही स्प्लिट से आएँ। रेफ़रेंस में `caption_strategy` को `null` रखें ताकि एडिट वाला कैप्शन इस्तेमाल हो।

<details>
<summary>अलग वैलिडेशन सेट के साथ पूरा डेटालोडर</summary>

```json
[
  {
    "id": "train-edits",
    "type": "local",
    "instance_data_dir": "/datasets/label-edits/train/after",
    "caption_strategy": "textfile",
    "resolution": 1024,
    "resolution_type": "pixel_area",
    "crop": true,
    "crop_style": "center",
    "crop_aspect": "square",
    "cache_dir_vae": "cache/vae/ideogram46/label-edits/train/after",
    "conditioning_data": [
      "train-references"
    ]
  },
  {
    "id": "train-references",
    "type": "local",
    "dataset_type": "conditioning",
    "conditioning_type": "reference_strict",
    "source_dataset_id": "train-edits",
    "instance_data_dir": "/datasets/label-edits/train/before",
    "caption_strategy": null,
    "cache_dir_vae": "cache/vae/ideogram46/label-edits/train/before"
  },
  {
    "id": "validation-edits",
    "type": "local",
    "dataset_type": "eval",
    "instance_data_dir": "/datasets/label-edits/validation/after",
    "caption_strategy": "textfile",
    "resolution": 1024,
    "resolution_type": "pixel_area",
    "crop": true,
    "crop_style": "center",
    "crop_aspect": "square",
    "cache_dir_vae": "cache/vae/ideogram46/label-edits/validation/after",
    "conditioning_data": [
      "validation-references"
    ]
  },
  {
    "id": "validation-references",
    "type": "local",
    "dataset_type": "conditioning",
    "conditioning_type": "reference_strict",
    "source_dataset_id": "validation-edits",
    "instance_data_dir": "/datasets/label-edits/validation/before",
    "caption_strategy": null,
    "cache_dir_vae": "cache/vae/ideogram46/label-edits/validation/before"
  },
  {
    "id": "text-embeds",
    "type": "local",
    "dataset_type": "text_embeds",
    "default": true,
    "cache_dir": "cache/text/ideogram46/label-edits"
  }
]
```

</details>

`eval` डेटासेट ट्रेनिंग में शामिल नहीं होता। Kontext से अलग, यहाँ इमेज पेयर पर वैलिडेशन के लिए `validation_using_datasets` चालू करें। `eval_dataset_id` में वैलिडेशन **टार्गेट** का ID दें, रेफ़रेंस का नहीं। अलग सेट अभी तैयार नहीं है तो पेयरिंग जाँचने के लिए अस्थायी तौर पर `train-edits` चुन सकते हैं। उससे नए डेटा पर मॉडल की क्षमता पता नहीं चलेगी।

### एडिट निर्देश लिखें

`after/bottle-001.txt` में एक लाइन में एक निर्देश लिखें। उदाहरण के लिए, “नीचे की लाइन में ‘250 ml’ को ‘330 ml’ करें। फ़ॉन्ट, लाइन की जगह, लेबल की डिज़ाइन और बोतल वैसी ही रखें।” स्ट्रक्चर्ड फ़ॉर्मैट के लिए एक लाइन में JSON `instruction_caption` लिखें और बदलाव व सुरक्षित रखने वाली चीज़ें अलग रखें। 4.6 एडिट निर्देश को वैसे ही इस्तेमाल करता है जैसे वह दिया गया है। [आधिकारिक निर्देश स्कीमा](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/prompting.md#instruction-caption-schema)

- **सटीक एडिट।** पेयर में केवल निर्देश वाला बदलाव और उसके स्वाभाविक असर, जैसे छाया, अलग होने चाहिए। क्रॉप, एक्सपोज़र या कम्प्रेशन का ऐसा अंतर न रखें जो एडिट से जुड़ा न हो।
- **कई रेफ़रेंस।** `conditioning_data` में और ID जोड़ें। निर्देश में सभी रेफ़रेंस एक साथ चाहिए तो `conditioning_multidataset_sampling=combined` रखें। एडिट की जाने वाली इमेज पहले रखें। सभी फ़ोल्डर में मैचिंग फ़ाइलें रखें और निर्देश में रेफ़रेंस को क्रम से पहचानें। अलग फ़्रेमिंग वाले सहायक रेफ़रेंस के लिए `reference_loose` रखें। combined मोड में निर्देश टार्गेट पर रखें।
- **रिस्टोरेशन।** अगर केवल साफ़ मूल इमेज हैं, तो पहले से बने रेफ़रेंस को जोड़ने **की जगह** ट्रेनिंग टार्गेट में नीचे का ब्लॉक मिलाएँ। SimpleTuner स्टार्टअप पर धुंधली कॉपी बनाकर सहेजता है। साफ़ इमेज टार्गेट बनी रहती है। उदाहरण के लिए “इमेज की सामग्री बदले बिना धुंधलापन हटाएँ” लिखें। वैलिडेशन के लिए अलग पेयर रखें। [अन्य कंडीशनिंग जनरेटर](../CONTROLNET.hi.md)

```json
{
  "conditioning": [
    {
      "type": "superresolution",
      "blur_type": "gaussian",
      "blur_radius": 3.0,
      "add_noise": false
    }
  ]
}
```

## 4. ट्रेनिंग चलाएँ और वैलिडेशन देखें

```bash
simpletuner train
```

पहली रन में ट्रेनिंग से पहले मेटाडेटा, VAE लैटेंट और टेक्स्ट एम्बेडिंग तैयार होते हैं। पहले और बाद की इमेजों के लिए और ट्रेनिंग व वैलिडेशन के लिए कैश अलग रखें। 4.0 के कैश का दोबारा इस्तेमाल न करें और न ही 4.0 की ट्रेनिंग को 4.6 पर रिज़्यूम करें। लैटेंट नॉर्मलाइज़ेशन अलग है।

आधिकारिक 4.6 मॉडल की `main` ब्रांच के लिए SimpleTuner कैश लिखने से पहले अलग टेक्स्ट प्रोजेक्शन कॉम्पोनेंट ([BF16](https://huggingface.co/SimpleTuner/ideogram4.6-component-text-projection-bf16) / [FP8](https://huggingface.co/SimpleTuner/ideogram4.6-component-text-projection-fp8) / [NF4](https://huggingface.co/SimpleTuner/ideogram4.6-component-text-projection-nf4)) लोड करता है। इससे Qwen की 13 लेयर के फ़ीचर प्रोजेक्ट करने के लिए ट्रांसफ़ॉर्मर का शार्ड डाउनलोड करने की ज़रूरत नहीं पड़ती। कस्टम 4.6 चेकपॉइंट और दूसरे रिविज़न अपने प्रोजेक्शन वेट इस्तेमाल करते हैं।

प्रोजेक्शन से हर टोकन के फ़ीचर 53,248 से घटकर 4,608 हो जाते हैं। BF16 में 512 टोकन का कैप्शन प्रोजेक्शन के बाद लगभग 4.5 MiB और उससे पहले 104 MiB लेता है। मूल फ़ीचर रखने के लिए `--text_embed_full_cache` सेट करें। टेक्स्ट एनकोडर को ट्रेन करते समय या `llm_cond_norm` या `llm_cond_proj` पर LoRA लगाते समय भी SimpleTuner मूल फ़ीचर रखता है।

प्रोजेक्ट किए गए फ़ीचर की कैश कुंजी में प्रोजेक्शन का स्रोत और रिविज़न शामिल हैं। अपडेट के बाद पहली रन में 4.6 की पुरानी प्रोजेक्टेड कैश एंट्रियाँ दोबारा बनती हैं।

SimpleTuner का 4.6 वैलिडेशन CFG के बिना सैंपल करता है। 12 स्टेप से शुरू करें और नेगेटिव प्रॉम्प्ट, 4.0 का प्रॉम्प्ट अपसैंपलर तथा अलग अनकंडीशनल ट्रांसफ़ॉर्मर न इस्तेमाल करें। चेकपॉइंट की तुलना में वही पेयर, सीड और रिज़ॉल्यूशन रखें। रेफ़रेंस, टार्गेट और बनी इमेज साथ देखें। अलग से जाँचें कि माँगा गया बदलाव हुआ और बाकी हिस्सा वैसा ही रहा।

### पहली रन के बाद क्या बदलें

पहली तुलना के लिए रैंक 32 और स्टार्टर की लर्निंग रेट रखें। ट्रेनिंग लंबी करने से पहले एक शुरुआती चेकपॉइंट सहेजकर देखें। एडिट कमज़ोर है तो पहले पेयर का अलाइनमेंट और निर्देश जाँचें। बाद का चेकपॉइंट निर्देश बेहतर मानता है लेकिन बाकी चीज़ें भी फिर से बनाता है, तो रैंक बढ़ाने या ज़्यादा ट्रेन करने से पहले उसी वैलिडेशन डेटा पर शुरुआती चेकपॉइंट से तुलना करें।

### इन्फ़रेंस में Snapback

SimpleTuner के वैलिडेशन में मॉडल का मूल आउटपुट दिखता है। आधिकारिक इन्फ़रेंस और ComfyUI के एडिट वर्कफ़्लो में **Snapback** भी इस्तेमाल हो सकता है। यह डिकोड किए गए आउटपुट की पहली रेफ़रेंस इमेज से तुलना करता है और जहाँ बदलाव कम है वहाँ मूल पिक्सेल वापस मिलाता है। लगातार छोटे एडिट में यह उपयोगी है, लेकिन हल्का रंग या पूरी इमेज पर किया गया सूक्ष्म बदलाव मिट भी सकता है। पहले बेस मॉडल और LoRA की तुलना Snapback के बिना करें, फिर अपने इन्फ़रेंस वर्कफ़्लो में उसे आज़माएँ। [Snapback का आधिकारिक विवरण](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/inference.md#keeping-unedited-pixels-exact-snapback)

## 5. सामान्य समस्याएँ

| समस्या | पहले क्या देखें |
| --- | --- |
| रेफ़रेंस नहीं मिला या प्रीव्यू टेक्स्ट-टू-इमेज जैसा है | रिलेटिव पाथ, एक्सटेंशन, `conditioning_data`, `source_dataset_id` और उदाहरण की वैलिडेशन सेटिंग देखें। |
| एडिट में विषय की जगह या फ़्रेमिंग बदलती है | मूल पेयर का अलाइनमेंट और साझा क्रॉप देखें। अलाइन पेयर में स्ट्रिक्ट मोड रखें। |
| पहले स्टेप से पहले मेमोरी कम पड़ती है | `offload_during_startup=true` आज़माएँ। ट्रेनिंग के दौरान भी दिक्कत हो तो कम रेफ़रेंस, कम रिज़ॉल्यूशन या नेटिव क्वांटाइज़्ड फ़्लेवर चुनें। |
| छोटा टेक्स्ट या हल्का सुधार गायब हो जाता है | देखें कि ट्रेनिंग क्रॉप और रिज़ॉल्यूशन में वह दिखता है या नहीं। Snapback के बिना आउटपुट से तुलना करें। |
| वैलिडेशन नहीं चलता | `ideogram_validation=true` और `validation_steps` में पॉज़िटिव अंतराल रखें। लॉग में मिले एडिट वैलिडेशन पेयर की संख्या देखें। |

## Ideogram 4.0

4.0 के लिए `model_flavour=fp8` या `model_flavour=nf4` रखें। फ़्लेवर न देने पर आधिकारिक 4.0 रिपॉज़िटरी चुनने से भी वही पुराना फ़्लेवर मिलेगा। अपने 4.0 चेकपॉइंट के लिए फ़्लेवर स्पष्ट रूप से सेट करें। 4.0 केवल टेक्स्ट-टू-इमेज के लिए है, प्रोजेक्टेड टेक्स्ट कैश इस्तेमाल कर सकता है और 4.6 का असिस्टेंट लोड नहीं करता। पुराना प्रॉम्प्ट अपसैंपलर और असिमेट्रिक CFG केवल 4.0 पर लागू हैं।
