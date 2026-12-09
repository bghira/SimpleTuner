# Ideogram 4.6 Dev क्विकस्टार्ट

`model_family=ideogram` का डिफ़ॉल्ट चेकपॉइंट Ideogram 4.6 Dev है। BF16 रिलीज़ (`model_flavour=4.6`) टेक्स्ट-टू-इमेज और वैकल्पिक रेफ़रेंस इमेज के साथ ट्रेनिंग का समर्थन करती है। इस्तेमाल किए जाने वाले Hugging Face रिपॉज़िटरी का एक्सेस लें।

## ट्रेनिंग शुरू करें

[इंस्टॉलेशन गाइड](../INSTALL.hi.md) से SimpleTuner इंस्टॉल करें। रिपॉज़िटरी से BF16 स्टार्टर और साझा डेटालोडर कॉपी करें, फिर ट्रेनिंग शुरू करें। यह उदाहरण Domokun डेमो डेटासेट इस्तेमाल करता है और वैलिडेशन चालू रखता है।

```bash
mkdir -p config/examples/_shared
cp simpletuner/examples/ideogram/4.6/default/peft-lora/config.json config/config.json
cp simpletuner/examples/_shared/multidatabackend-ideogram46-dreambooth-1024px.json config/examples/_shared/
simpletuner train
```

## चेकपॉइंट और साथ दिए गए प्रीसेट

| फ़्लेवर | प्रकाशित वेट | साथ दिए गए LoRA प्रीसेट |
| --- | --- | --- |
| `4.6` | [BF16](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) | `default`, `48g`, `80g` |
| `4.6-fp8` | [FP8](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8) | `24g`, `32g` |
| `4.6-nf4` | [NF4](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-nf4) | BF16 स्टार्टर इस्तेमाल करें और फ़्लेवर बदलें |

प्रकाशित वेट लोड करने के लिए `base_model_precision=no_change` और ट्रेनिंग के लिए `mixed_precision=bf16` रखें। केवल BF16 ट्रांसफ़ॉर्मर वेट लगभग 18 GiB लेते हैं। एक्टिवेशन, असिस्टेंट, टेक्स्ट एन्कोडर और वैलिडेशन के लिए अलग मेमोरी चाहिए। बैच साइज़ 1 और ग्रेडिएंट चेकपॉइंटिंग से शुरू करें। VRAM टियर शुरुआती सेटिंग हैं, 4.6 की मापी हुई न्यूनतम ज़रूरतें नहीं। CUDA पर कम मेमोरी के लिए नेटिव FP8 या NF4 आज़माएँ। NF4 के लिए CUDA और bitsandbytes चाहिए। Apple Silicon पर BF16 इस्तेमाल करें। MPS पर FP8 लोड होते समय डीक्वांटाइज़ होता है, इसलिए मॉडल मेमोरी नहीं बचती।

## LoRA और वैलिडेशन

ये उदाहरण स्टैंडर्ड PEFT LoRA इस्तेमाल करते हैं और `lora_format=comfyui` से ComfyUI की फ़्यूज़्ड कीज़ में एक्सपोर्ट करते हैं। टारगेट में फ़्यूज़्ड QKV, अटेंशन आउटपुट और फ़ीड-फ़ॉरवर्ड प्रोजेक्शन हैं। तीनों 4.6 फ़्लेवर की स्टैंडर्ड LoRA ट्रेनिंग में [Ostris Ideogram 4.6](https://huggingface.co/ostris/ideogram_4_training_adapter/blob/main/ideogram46_training_adapter_v1.safetensors) डिफ़ॉल्ट रूप से फ़्रोज़न असिस्टेंट के रूप में लोड होता है। डाउनलोड और लोड रोकने के लिए `disable_assistant_lora=true` या दूसरा अडैप्टर चुनने के लिए `assistant_lora_path` सेट करें। वैलिडेशन के दौरान यह डिफ़ॉल्ट रूप से बंद रहता है।

सैंपल के लिए `ideogram_validation=true` रखें और `validation_num_inference_steps=12` से शुरू करें। Ideogram 4.6 में CFG, नेगेटिव प्रॉम्प्ट या अलग अनकंडीशनल ट्रांसफ़ॉर्मर नहीं है। 4.0 का प्रॉम्प्ट अपसैम्पलर बंद रखें।

## कैप्शन, रेफ़रेंस और कैश

टेक्स्ट-टू-इमेज ट्रेनिंग के लिए अपने कैप्शन दें या [साथ दिए डेटालोडर](https://github.com/bghira/SimpleTuner/blob/main/simpletuner/examples/_shared/multidatabackend-ideogram46-dreambooth-1024px.json) में बदलाव करें। `ideogram_auto_json=true` सादा टेक्स्ट Ideogram JSON स्कीमा में रखता है। स्ट्रक्चर्ड कैप्शन में `high_level_description`, `style_description` और बैकग्राउंड व एलिमेंट वाला `compositional_deconstruction` दे सकते हैं। बिना रेफ़रेंस डेटासेट के यही मॉडल टेक्स्ट-टू-इमेज ट्रेनिंग करता है।

एडिट ट्रेनिंग के लिए `conditioning_data` से एक या अधिक कंडीशनिंग डेटासेट को टारगेट से जोड़ें और फ़ाइलनाम के आधार पर जोड़े बनाएँ। एक जैसे क्रॉप के लिए `reference_strict` और अलग आस्पेक्ट रेशियो के लिए `reference_loose` चुनें। प्रीप्रोसेसिंग के बाद रेफ़रेंस के दोनों आयाम 32 पिक्सेल के गुणज होने चाहिए। टारगेट कैप्शन में एडिट निर्देश दें। `instruction_caption` वाले JSON समेत निर्देश जस के तस रहते हैं। जोड़े वाले रेफ़रेंस के वैलिडेशन के लिए `validation_using_datasets=true` रखें या प्रॉम्प्ट लाइब्रेरी में रेफ़रेंस इमेज दें। उदाहरण के लिए [डेटालोडर गाइड](../DATALOADER.hi.md) देखें।

4.0 से बदलते समय नए कैश और आउटपुट डायरेक्टरी इस्तेमाल करें। 4.6 के VAE लेटेंट की नॉर्मलाइज़ेशन अलग है। टेक्स्ट कैश में Qwen की 13 लेयर के बिना प्रोजेक्शन वाले फ़ीचर रखे जाते हैं। पैडिंग के बिना 512 टोकन का कैप्शन सीरियलाइज़ेशन से पहले लगभग 104 MiB लेता है। उदाहरण `cache/vae/ideogram46` और `cache/text/ideogram46` इस्तेमाल करते हैं। 4.0 के चेकपॉइंट या अडैप्टर से रिज़्यूम करने के बजाय नया रन शुरू करें।

## Ideogram 4.0

Ideogram 4.0 के लिए `model_flavour=fp8` या `model_flavour=nf4` चुनें। बिना फ़्लेवर दिए आधिकारिक 4.0 रिपॉज़िटरी तय करने पर भी पुराना फ़्लेवर चुना जाता है। कस्टम 4.0 चेकपॉइंट के लिए फ़्लेवर साफ़ तौर पर दें। 4.0 केवल टेक्स्ट-टू-इमेज के लिए है, प्रोजेक्ट किया हुआ टेक्स्ट कैश इस्तेमाल कर सकता है और 4.6 असिस्टेंट लोड नहीं करता। उसका CFG, `ideogram_load_unconditional_transformer` और प्रॉम्प्ट अपसैम्पलर 4.0 के लिए हैं।
