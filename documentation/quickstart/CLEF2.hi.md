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
