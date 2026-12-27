# Clef-2 से सहायता अनुरोध सही टीम को भेजें

[Cloudflare/clef-2](https://huggingface.co/Cloudflare/clef-2) एक ही पास में सभी प्रश्नों के विकल्पों को अंक देता है। इस उदाहरण में यह सहायता टीम चुनता है और ज़रूरी अनुरोध पहचानता है। दो प्रशिक्षण रिकॉर्ड और एक मूल्यांकन रिकॉर्ड से सेटअप की जाँच करें। गुणवत्ता मापने के लिए अधिक उदाहरण लें।

[इंस्टॉलेशन](../INSTALL.hi.md) के बाद BF16 संस्करण के लिए डिस्क पर लगभग 106 GiB और चेकपॉइंट के लिए अतिरिक्त जगह रखें। दोनों मोड Qwen4-35B-A3B MoE बैकबोन और 10.9 करोड़ पैरामीटर वाला संयुक्त हेड लोड करते हैं। ब्लॉक स्वैपिंग से n-gram तालिका होस्ट की RAM में रहती है। `trust_remote_code` चालू करने से पहले तय संस्करण का कोड जाँचें।

## 1. रिकॉर्ड तैयार करें

रिपॉज़िटरी के मूल फ़ोल्डर में `config/clef2` और डेटा के दोनों फ़ोल्डर बनाएँ। नीचे दी गई सामग्री संबंधित फ़ाइलों में रखें। JSONL फ़ाइलें सभी उपफ़ोल्डरों में खोजी जाती हैं, इसलिए मूल्यांकन फ़ोल्डर को प्रशिक्षण फ़ोल्डर से बाहर रखें।

`data/clef2/train/tickets.jsonl`

```jsonl
{"state":"Please send a copy of my invoice.","questions":{"team":{"type":"choice","criteria":{"billing":"Invoices","support":"Service issues"}},"urgent":{"type":"noul","instructions":"Is the customer blocked?"}},"targets":{"team":"billing","urgent":false}}
{"state":"Our service is down for everyone.","questions":{"team":{"type":"choice","criteria":{"billing":"Invoices","support":"Service issues"}},"urgent":{"type":"noul","instructions":"Is the customer blocked?"}},"targets":{"team":"support","urgent":true}}
```

`data/clef2/dev/tickets.jsonl`

```jsonl
{"state":"Can I get the invoice for July?","questions":{"team":{"type":"choice","criteria":{"billing":"Invoices","support":"Service issues"}},"urgent":{"type":"noul","instructions":"Is the customer blocked?"}},"targets":{"team":"billing","urgent":false}}
```

`choice` के लिए विकल्प की ID, `noul` के लिए बूलियन और `score` के लिए शून्य से शुरू होने वाला इंडेक्स दें। हर पंक्ति में कम से कम एक प्रश्न का लेबल दें। बाकी प्रश्न संदर्भ देते हैं। इमेज, वीडियो और आंशिक लेबल के लिए [निर्णय रिकॉर्ड](../DATALOADER.hi.md#decision) देखें।

## 2. प्रशिक्षण का भाग चुनें

दोनों फ़ाइलें सहेजें। WebUI में **Clef-2 → Decision head only** चुनें, दोनों निर्णय डेटासेट जोड़ें और **Validation → Held-out decision datasets** में `dev` चुनें।

`config/clef2/multidatabackend.json`

```json
[
  {
    "id": "train",
    "type": "local",
    "dataset_type": "decision",
    "instance_data_dir": "data/clef2/train"
  },
  {
    "id": "dev",
    "type": "local",
    "dataset_type": "decision",
    "instance_data_dir": "data/clef2/dev"
  }
]
```

`config/clef2/config.json`

```json
{
  "model_family": "clef2",
  "model_flavour": "base",
  "pretrained_model_name_or_path": "Cloudflare/clef-2",
  "trust_remote_code": true,
  "model_type": "full",
  "data_backend_config": "config/clef2/multidatabackend.json",
  "output_dir": "output/clef2",
  "mixed_precision": "bf16",
  "train_batch_size": 1,
  "gradient_accumulation_steps": 1,
  "gradient_checkpointing": true,
  "musubi_blocks_to_swap": 1,
  "tokenizer_max_length": 512,
  "optimizer": "torch-adamw",
  "learning_rate": 0.00002,
  "lr_scheduler": "constant",
  "lr_warmup_steps": 0,
  "num_train_epochs": 1,
  "max_train_steps": 0,
  "checkpoint_step_interval": 2,
  "eval_dataset_id": [
    "dev"
  ],
  "eval_steps_interval": 1,
  "num_eval_images": 1,
  "tracker_project_name": "clef2-tickets",
  "report_to": "none",
  "seed": 42
}
```

`full` केवल संयुक्त हेड को अपडेट करता है। **Qwen4 backbone adapters** के लिए नीचे दी गई कुंजियाँ बदलें और नया आउटपुट फ़ोल्डर चुनें। संयुक्त हेड स्थिर रहता है। बैकबोन पर [Qwen4 की मेमोरी सेटिंग](QWEN4.hi.md#performance-tuning) भी लागू होती हैं। LoKr के लिए `lora_type` को `lycoris` पर सेट करें और `lycoris_config` में LoKr JSON फ़ाइल दें।

```json
{
  "model_type": "lora",
  "lora_type": "standard",
  "lora_rank": 16,
  "lora_alpha": 16,
  "output_dir": "output/clef2-lora"
}
```

### प्रशिक्षण की गति

BF16 में हर ऑप्टिमाइज़र चरण ने दो लेबल वाले सवालों वाला एक कृत्रिम टिकट संसाधित किया। बैच का आकार 1 था और ग्रेडिएंट चेकपॉइंटिंग चालू थी। हर कॉलम में प्रति चरण औसत समय सेकंड में है। हर लंबाई पर दो शुरुआती चरणों के बाद क्रमशः 10, 8 और 6 चरण मापे गए। इस दौरान मूल्यांकन या सेव नहीं किया गया। ये आँकड़े केवल गति दिखाते हैं।

| डिवाइस | प्रशिक्षण | 209–210 टोकन | 1024 टोकन | 2048 टोकन | अधिकतम VRAM |
| --- | --- | ---: | ---: | ---: | ---: |
| H100 SXM 80 GB | केवल हेड | 0.228 | 0.278 | 0.359 | 68.17 GiB |
| H100 SXM 80 GB | LoRA (r=16, α=16) | 0.704 | 0.730 | 0.751 | 70.98 GiB |
| H100 SXM 80 GB | LoKr (dim=2, α=2, factor=4, ×0.5) | 0.936 | 0.781 | 0.963 | 70.91 GiB |
| M3 Max 128 GiB | केवल हेड | 1.871 | 1.970 | 2.589 | — |
| M3 Max 128 GiB | LoRA (r=16, α=16) | 1.257 | 3.371 | 6.714 | — |
| M3 Max 128 GiB | LoKr (dim=2, α=2, factor=4, ×0.5) | 3.309 | 5.688 | 9.468 | — |

केवल हेड वाले दोनों परीक्षणों में `musubi_blocks_to_swap` को `0` रखा गया। इससे n-gram तालिका अपने आप होस्ट की RAM में रहती है। H100 पर अडैप्टर के लिए इस सेटिंग के साथ `ramtorch` को `true` और `ramtorch_transformer_percent` को `0` रखा गया। इससे केवल तालिका CPU पर रहती है और LoKr का बायपास मोड भी चालू होता है। GPU मेमोरी हर 0.5 सेकंड में मापी गई, इसलिए थोड़े समय के लिए खपत इससे ज़्यादा हो सकती है।

M3 Max पर अडैप्टर के प्रशिक्षण में एक डिकोडर ब्लॉक स्वैप किया गया। ईगर मोड में Qwen4 समर्थित फ़्रीज़ किए गए एक्सपर्ट और समूहों में RMSNorm के लिए Metal शेडर इस्तेमाल करता है। बैकबोन के प्रशिक्षण में गेटेड डेल्टा अटेंशन और कॉज़ल कन्वोल्यूशन भी तेज़ होते हैं। फ़्लोटिंग पॉइंट गणनाओं का क्रम बदलने से अडैप्टर के ग्रेडिएंट में फ़र्क आ सकता है। LoKr की JSON फ़ाइल में `bypass_mode` को `true` करने पर M3 Max ने इन्हीं लंबाइयों के लिए प्रति चरण क्रमशः 1.425, 4.421 और 8.047 सेकंड लिए।

Apple M5 GPU पर SimpleTuner, M3 कर्नेल को बिना बदले अपने आप Metal 4 शेडर पाथ सक्षम करता है: फ़्रीज़ किए गए एक्सपर्ट के लिए Metal 4 `mpp::tensor_ops::matmul2d` न्यूरल एक्सलरेटर (`simdgroup_matrix` फ़ॉलबैक सहित), गेटेड डेल्टा अटेंशन के लिए 8-simdgroup थ्रेडग्रुप-कैश्ड स्कैन और दो-पास समवर्ती `qk_grad`, समय-समानांतर वेट ग्रेडिएंट के साथ 4-चैनल वेक्टराइज़्ड कॉज़ल कन्वोल्यूशन, तथा समूहबद्ध RMSNorm के लिए 64-पंक्ति की कम सीमा। Apple M5 Pro (16 GPU कोर, 48 GiB यूनिफ़ाइड मेमोरी, macOS 27.3, PyTorch 2.16.0) पर अलग BF16 कर्नेल बेंचमार्क में M5 पाथ 2,048 टोकन पर एक्सपर्ट के लिए **1.94×** तेज़ (10.69 ms फ़ॉरवर्ड / 8.94 ms बैकवर्ड बनाम M3 शेडर पर 19.39 ms / 18.67 ms) और 4,096 टोकन पर **~2.7×** तेज़, 2,048 टोकन पर गेटेड डेल्टा अटेंशन के लिए **1.29–1.31×** तेज़ (15.98 ms बनाम 20.65 ms), कॉज़ल कन्वोल्यूशन के फ़ॉरवर्ड व बैकवर्ड पास में **1.43–4.38×** तेज़, और 64–512 पंक्तियों के समूहबद्ध RMSNorm के लिए PyTorch की तुलना में **1.4–4.3×** तेज़ रहे, और आउटपुट संदर्भ से मेल खाते रहे। पूर्ण BF16 Clef-2 प्रशिक्षण को 48 GiB से अधिक यूनिफ़ाइड मेमोरी चाहिए, इसलिए M5 पर एंड-टू-एंड प्रशिक्षण के लिए अधिक मेमोरी वाला कॉन्फ़िगरेशन (जैसे 96+ GiB) आवश्यक है।

8,192 टोकन पर H100 में तीन शुरुआती चरणों के बाद 16 चरणों का औसत समय केवल हेड के लिए **0.823 सेकंड**, LoRA के लिए **1.184 सेकंड** और LoKr के लिए **1.406 सेकंड** था। दोनों अडैप्टर में [Qwen4 की H100 सेटिंग](QWEN4.hi.md#performance-tuning) के साथ `unsloth` से चेकपॉइंट इनपुट CPU पर रखे गए और प्रीफ़ेच व Inductor का क्षेत्रीय कंपाइलेशन चालू किया गया। LoRA का रैंक और अल्फ़ा 16 रखा गया। लोडिंग और कंपाइलेशन समेत सर्वर शुरू होने के 268 सेकंड बाद LoRA का पहला चरण पूरा हुआ।

## 3. प्रशिक्षण और मूल्यांकन चलाएँ

रिपॉज़िटरी के मूल फ़ोल्डर से सर्वर शुरू करें। प्रगति WebUI में देखें या दूसरे टर्मिनल से दोनों अनुरोध भेजें।

```bash
simpletuner server --port 8001 --env clef2
```

```bash
curl -fsS http://127.0.0.1:8001/api/training/status
curl -fsS http://127.0.0.1:8001/api/training/events
```

`loss/val/dev` और `eval/decision_accuracy/dev` पहले हर रिकॉर्ड के लेबल वाले प्रश्नों का औसत निकालते हैं और फिर सभी रिकॉर्ड को समान भार देते हैं। दोबारा शुरू करते समय मोड, डेटा, सैंपलर और प्रक्रियाओं का विन्यास बनाए रखें और `resume_from_checkpoint` को `latest` पर सेट करें।

## 4. परिणाम फिर लोड करें

अगर Cloudflare का `load_release_model` बताता है कि `xgrammar` उपलब्ध नहीं है, तो अपने इन्फ़रेंस एनवायरनमेंट में `python -m pip install xgrammar` चलाएँ। SimpleTuner के Qwen4 लोडर से प्रशिक्षण के लिए इस पैकेज की ज़रूरत नहीं है।

उसी [संस्करण और लोडर](https://huggingface.co/Cloudflare/clef-2#usage) से `model` और `processor` प्राप्त करें। हेड के लिए निर्यात किए गए वेट `model.head` में लोड करें। संबंधित `joint_head_config.json` उसी फ़ोल्डर में है।

```python
from safetensors.torch import load_file

model.head.load_state_dict(load_file("output/clef2/pipeline/joint_head.safetensors"), strict=True)
```

PEFT LoRA के लिए मूल हेड रखें और अडैप्टर को बैकबोन पर लगाएँ। LoKr के लिए निर्यात किए गए README और `lycoris_config.json` का उपयोग करें।

```python
model.language_model.load_adapter("output/clef2-lora")
```
