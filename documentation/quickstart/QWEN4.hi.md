# टेक्स्ट और चैट रिकॉर्ड से Qwen4 LoRA का प्रशिक्षण

इस गाइड में [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) सहायता अनुरोधों को `billing` या `access` में बाँटना सीखता है। चार अपडेट में डेटा जाँचें, दो नए अनुरोधों पर मूल्यांकन करें, LoRA सहेजें और इन्फ़रेंस के लिए लोड करें। यह छोटा डेटासेट प्रक्रिया जाँचने के लिए है। सटीकता मापने के लिए अधिक उदाहरण लें।

**सुपरवाइज़्ड फ़ाइन-ट्यूनिंग** में जवाबों पर प्रशिक्षण होता है। **प्रीट्रेनिंग जारी रखने** के लिए कच्चा टेक्स्ट इस्तेमाल होता है। दोनों अगले टोकन का अनुमान लगाते हैं। SimpleTuner बेस मॉडल को स्थिर रखकर PEFT LoRA या LyCORIS LoKr अडैप्टर अपडेट करता है। यहाँ सभी वेट का प्रशिक्षण या शून्य से प्रीट्रेनिंग समर्थित नहीं है।

## 1. मेमोरी की योजना और इंस्टॉलेशन

[Qwen4](https://huggingface.co/blog/qwen4) में लगभग 35 अरब मुख्य पैरामीटर और लेयर की n-gram एम्बेडिंग तालिका में 20.5 अरब अतिरिक्त पैरामीटर हैं। केवल BF16 वेट के लिए करीब 104 GiB चाहिए। डाउनलोड, चेकपॉइंट और कैश के लिए अतिरिक्त डिस्क और ऐक्टिवेशन के लिए VRAM रखें। उदाहरण में H200 या B200 जैसा एक बड़ी मेमोरी वाला BF16 GPU माना गया है। कम मेमोरी पर पहले भाग 7 देखें।

टेक्स्ट वैलिडेशन वाला संस्करण [#3987](https://github.com/bghira/SimpleTuner/pull/3987) इस्तेमाल करें। यदि PR खुला है तो क्लोन करने के बाद नई डायरेक्टरी में `git fetch origin pull/3987/head` और `git switch --detach FETCH_HEAD` चलाएँ। ये कमांड Linux और CUDA 13.2 संगत ड्राइवर के लिए हैं। दूसरे प्लेटफ़ॉर्म के लिए [इंस्टॉलेशन](../INSTALL.hi.md) देखें। बाकी कमांड रिपॉज़िटरी की मूल डायरेक्टरी से चलाएँ।

```bash
git clone https://github.com/bghira/SimpleTuner.git
cd SimpleTuner
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[cuda]' --extra-index-url https://download.pytorch.org/whl/cu132
simpletuner text inspect --help
```

`trust_remote_code` चालू करने से पहले मॉडल का कोड जाँचें। निरीक्षण में भी टोकनाइज़र और प्रोसेसर चलते हैं। डिफ़ॉल्ट Hub ID के लिए SimpleTuner एक निश्चित रिविज़न इस्तेमाल करता है। इन्फ़रेंस में भी वही रखें।

## 2. प्रशिक्षण और मूल्यांकन डेटा अलग रखें

नए फ़ोल्डर इस्तेमाल करें। ये कमांड दो UTF-8 JSONL फ़ाइलें बनाती या बदलती हैं। हर लाइन में एक पूरा रिकॉर्ड है। खोज सबफ़ोल्डर में भी होती है, इसलिए मूल्यांकन फ़ोल्डर को प्रशिक्षण फ़ोल्डर से बाहर रखें।

```bash
mkdir -p config/qwen4 data/qwen4/train data/qwen4/dev
cat > data/qwen4/train/samples.jsonl <<'JSONL'
{"prompt":"Route: I was charged twice.","completion":"billing"}
{"prompt":"Route: Reset my password.","completion":"access"}
{"prompt":"Route: Change my card.","completion":"billing"}
{"prompt":"Route: My account is locked.","completion":"access"}
JSONL
cat > data/qwen4/dev/samples.jsonl <<'JSONL'
{"prompt":"Route: I cannot sign in.","completion":"access"}
{"prompt":"Route: I need a refund.","completion":"billing"}
JSONL
```

वेट लोड करने से पहले प्रशिक्षण वाले टोकनाइज़र और चैट टेम्पलेट से दोनों सेट जाँचें।

```bash
simpletuner text inspect data/qwen4/train --trust-remote-code --context-length 2048
simpletuner text inspect data/qwen4/dev --trust-remote-code --context-length 2048
```

प्रशिक्षण में चार उदाहरण और आठ सुपरवाइज़्ड टोकन, मूल्यांकन में दो उदाहरण और चार सुपरवाइज़्ड टोकन मिलने चाहिए। कोई रिकॉर्ड सीमा से बाहर नहीं होना चाहिए। कुल और सुपरवाइज़्ड टोकन का अंतर बताता है कि जवाब के लिए मॉडल कितना संदर्भ पढ़ता है।

### प्रशिक्षण के टोकन चुनें

उदाहरणों की जगह JSONL, JSON ऐरे, हेडर और स्ट्रिंग फ़ील्ड वाली CSV या Parquet ले सकते हैं। एक फ़ाइल चुनने के लिए `record_file` में सापेक्ष पथ दें। नेस्टेड बातचीत की संरचना बनाए रखें।

```jsonl
{"text":"Each dispatch begins with a station code and ends with a timestamp."}
{"prompt":"Route: Send another receipt.","completion":"billing"}
{"messages":[{"role":"system","content":"Reply with a category."},{"role":"user","content":"I lost my password."},{"role":"assistant","content":"access"}]}
{"instruction":"Route this request","input":"The charge is incorrect.","output":"billing"}
{"conversations":[{"from":"human","value":"My login expired."},{"from":"gpt","value":"access"}]}
```

- **कच्चे टेक्स्ट** में जोड़े गए अंतिम चिह्न सहित हर अगला टोकन लक्ष्य है। लंबे दस्तावेज़ अर्थ के अनुसार बाँटें। हर रिकॉर्ड का संदर्भ अलग है।
- **प्रश्न और उत्तर**, Alpaca और ShareGPT में जवाब पर प्रशिक्षण होता है। अगर `prompt` और `completion` दोनों संदेशों की सूचियाँ हैं तो दूसरी सूची में केवल असिस्टेंट के जवाब लक्ष्य होते हैं।
- **चैट** की शुरुआत वैकल्पिक सिस्टम संदेश से करें। उपयोगकर्ता और असिस्टेंट बारी-बारी से बोलें। मॉडल असिस्टेंट के जवाब और टूल कॉल सीखता है। टूल के परिणाम संदर्भ हैं। ID और `reasoning_content` के लिए [रिकॉर्ड प्रारूप](../DATALOADER.hi.md) देखें।

### इमेज और वीडियो जोड़ें

`dataset_type` को `text` रखें। फ़ाइल पथ डेटासेट की मूल डायरेक्टरी के सापेक्ष दें। प्लेसहोल्डर न होने पर मीडिया उपयोगकर्ता के पहले संदेश में आता है। जगह तय करने के लिए हर प्रकार के प्लेसहोल्डर और फ़ाइल का क्रम मिलाएँ।

```jsonl
{"prompt":"Which fruit is shown?","completion":"A pear.","images":["media/pear.jpg"]}
{"messages":[{"role":"user","content":[{"type":"video"},{"type":"text","text":"What happens?"}]},{"role":"assistant","content":"A train stops."}],"videos":["media/train.mp4"],"media_kwargs":{"num_frames":8}}
```

वीडियो के लिए `num_frames` या `fps` चुनें। मीडिया के विस्तार और चैट प्रारूप के टोकन `tokenizer_max_length` में गिने जाते हैं। डिफ़ॉल्ट 16,384 है और सीमा 2–1,048,576 है। अधिक लंबे रिकॉर्ड जाँच में विफल होते हैं। मॉडल की सीमा से पहले मेमोरी या कंप्यूट कम पड़ सकता है।

### Hub से डेटासेट आयात करें

यह वैकल्पिक उदाहरण अलग फ़ोल्डर में नई फ़ाइल लिखता है। मैपिंग का क्रम `लक्ष्य=स्रोत` है। डेटा जाँचें, लंबी लाइनें ठीक करें और योजना में प्रशिक्षण फ़ोल्डर बदलें। मूल्यांकन के लिए उसी तरह का अलग डेटा रखें।

```bash
simpletuner text import tatsu-lab/alpaca data/alpaca/train.jsonl \
    --split train --limit 100 --column instruction=instruction \
    --column input=input --column output=output
simpletuner text inspect data/alpaca --trust-remote-code --context-length 2048
```

## 3. सैंपलिंग सेट करें

इसे `config/qwen4/multidatabackend.json` में सहेजें। अगले भाग का कॉन्फ़िगरेशन `dev` को मूल्यांकन के लिए रखता है।

```json
[
  {
    "id": "train",
    "type": "local",
    "dataset_type": "text",
    "instance_data_dir": "data/qwen4/train",
    "shuffle": true
  },
  {
    "id": "dev",
    "type": "local",
    "dataset_type": "text",
    "instance_data_dir": "data/qwen4/dev",
    "shuffle": false
  }
]
```

सैंपलर हर एपॉक में रिकॉर्ड ID का क्रम बदलता है। मूल क्रम के लिए `shuffle` को `false` करें। `repeats: 1` दो बार पढ़ता है। हर प्रोसेस को पूरा बैच देने के लिए अंत में रिकॉर्ड दोहराए जा सकते हैं। छोटे अनुक्रमों को सबसे लंबे अनुक्रम तक पैड किया जाता है। पैडिंग लॉस में नहीं गिनी जाती।

हर चुने गए सेट से पहले `num_eval_images` रिकॉर्ड क्रम से लिए जाते हैं, अंतिम अधूरा बैच भी। इस विकल्प का नाम इमेज मॉडल के साथ साझा है। Qwen4 में यह रिकॉर्ड गिनता है। मूल्यांकन बंद होने पर भी आरक्षित ID प्रशिक्षण में नहीं आते। कम से कम एक प्रशिक्षण सेट सक्रिय रखें।

WebUI में Model पेज पर **Qwen4** चुनें। **Dataset → Add text dataset** से हर फ़ोल्डर जोड़ें और **Preview first record** से जाँचें। **Validation → Held-out text datasets** में `dev` चुनें।

## 4. LoRA कॉन्फ़िगर करें

इसे `config/qwen4/config.json` में सहेजें। दोनों पथ उस फ़ोल्डर के सापेक्ष हैं जहाँ से आप SimpleTuner चलाते हैं।

```json
{
  "model_family": "qwen4",
  "model_flavour": "35b-a3b",
  "pretrained_model_name_or_path": "Qwen/Qwen4-35B-A3B",
  "trust_remote_code": true,
  "model_type": "lora",
  "lora_type": "standard",
  "lora_rank": 16,
  "lora_alpha": 16,
  "data_backend_config": "config/qwen4/multidatabackend.json",
  "output_dir": "output/qwen4",
  "mixed_precision": "bf16",
  "gradient_checkpointing": true,
  "tokenizer_max_length": 2048,
  "train_batch_size": 1,
  "gradient_accumulation_steps": 1,
  "optimizer": "torch-adamw",
  "learning_rate": 0.0001,
  "lr_scheduler": "constant",
  "lr_warmup_steps": 0,
  "num_train_epochs": 0,
  "max_train_steps": 4,
  "checkpoint_step_interval": 2,
  "eval_dataset_id": ["dev"],
  "evaluation_type": "text",
  "eval_steps_interval": 2,
  "num_eval_images": 2,
  "validation_prompt": "Route: I forgot my login details.",
  "validation_step_interval": 2,
  "validation_num_inference_steps": 16,
  "validation_preview": true,
  "validation_preview_steps": 1,
  "seed": 42,
  "tracker_project_name": "qwen4-routing",
  "report_to": "none"
}
```

रैंक और अल्फ़ा 16 के साथ भाषा डिकोडर के अटेंशन प्रोजेक्शन का प्रशिक्षण होता है। विज़न एनकोडर स्थिर रहता है। LoKr के लिए [LyCORIS सेटिंग](../OPTIONS.hi.md) और उसका अलग वेट प्रारूप इस्तेमाल करें।

वास्तविक प्रशिक्षण में `max_train_steps` और मूल्यांकन व चेकपॉइंट के अंतराल बढ़ाएँ। एपॉक से अवधि तय करने के लिए `max_train_steps` को 0 और `num_train_epochs` को धनात्मक संख्या रखें। हर प्रयोग के लिए नई आउटपुट डायरेक्टरी लें।

## 5. शुरू करें और प्रगति देखें

पर्यावरण का नाम देकर सर्वर चलाएँ। प्रशिक्षण अपने आप शुरू होगा। टर्मिनल खुला रखें।

```bash
simpletuner server --port 8001 --env qwen4
```

[WebUI](http://127.0.0.1:8001) खोलें या दूसरे टर्मिनल में प्रगति देखें।

```bash
curl -fsS http://127.0.0.1:8001/api/training/status
curl -fsS http://127.0.0.1:8001/api/training/events
```

अपडेट 2 और 4 पर चेकपॉइंट और मूल्यांकन परिणाम मिलेंगे। लॉस बताता है कि सही पिछला पाठ देने पर मॉडल अगले सही टोकन को कितनी संभावना देता है। जनरेट किया गया उत्तर दिखाता है कि अपने आउटपुट से आगे बढ़ने पर मॉडल क्या करता है।

| मेट्रिक | अर्थ |
| --- | --- |
| `language/cross_entropy` | प्रशिक्षण के सुपरवाइज़्ड टोकन की क्रॉस-एंट्रॉपी |
| `loss/val/dev` | सुपरवाइज़्ड टोकन की संख्या के अनुसार भारित औसत मूल्यांकन क्रॉस-एंट्रॉपी |
| `eval/perplexity/dev` | मूल्यांकन लॉस का एक्सपोनेंशियल। समान डेटा और टोकनाइज़र पर कम मान बेहतर है। |
| `eval/token_accuracy/dev` | उन लक्ष्यों का अनुपात जिनमें सबसे संभावित टोकन सही था |
| `eval/tokens/dev` | उत्तर समाप्ति चिह्नों सहित जाँचे गए अगले टोकन की संख्या |

कई सेट के लिए `eval_dataset_id` में ID की सूची दें। `pooled` में हर टोकन का भार समान है। `evaluation_type: "none"` से केवल निर्धारित लॉस मिलता है। एपॉक के आधार पर मूल्यांकन के लिए `eval_steps_interval` की जगह `eval_epoch_interval` दें।

`validation_preview_steps: 1` से `validation.text` इवेंट स्ट्रीम होते हैं। `callback:validation` पर `data.stream_id` के अनुसार समूह बनाएँ, `data.delta` जोड़ें और `data.done` सही होने पर `data.text` पढ़ें। जवाब `output/qwen4/validation_text/` में मिलते हैं। `validation_num_inference_steps` नए टोकन की सीमा है।

रुका हुआ प्रशिक्षण जारी रखने के लिए `resume_from_checkpoint` को `"latest"` करें और वही आउटपुट फ़ोल्डर रखें। डेटा, सीड, दोहराव, शफ़ल, बैच, ग्रेडिएंट संचय और वितरित संरचना समान रखें। चेकपॉइंट में सैंपलर की स्थिति और ऑप्टिमाइज़र स्टेट भी हैं।

## 6. अडैप्टर लोड करें और जवाबों की तुलना करें

`adapter_config.json` और `adapter_model.safetensors` को `output/qwen4/` में साथ रखें। प्रशिक्षण के बाद GPU खाली होने पर कोड `infer_qwen4.py` में सहेजें। यह वैलिडेशन वाला बेस रिविज़न, प्रोसेसर और चैट प्रारूप इस्तेमाल करता है। पूरा BF16 मॉडल एक GPU पर लोड होता है।

```python
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import Qwen4MoeForConditionalGeneration

from simpletuner.helpers.models.qwen4.model import REPO, REVISION, load_processor

source = Path(snapshot_download(REPO, revision=REVISION))
processor, encoder = load_processor(source)
tokenizer = processor.tokenizer
base = Qwen4MoeForConditionalGeneration.from_pretrained(
    source, dtype=torch.bfloat16, attn_implementation="sdpa", use_kernels=False
).to("cuda")
model = PeftModel.from_pretrained(base, "output/qwen4").eval()

prompt = "Route: I forgot my login details."
ids = encoder.render_tokens(
    [{"role": "user", "content": prompt}],
    add_generation_prompt=True,
    reasoning_effort="off",
)
x = torch.tensor([ids], device=model.device)


@torch.inference_mode()
def reply():
    sequence = model.generate(
        input_ids=x,
        attention_mask=torch.ones_like(x),
        do_sample=False,
        max_new_tokens=16,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    return tokenizer.decode(sequence[0, x.shape[1]:].tolist(), skip_special_tokens=True)


with model.disable_adapter():
    print("Base", reply())
print("LoRA", reply())
```

```bash
python infer_qwen4.py
```

पहली कॉल में अडैप्टर अस्थायी रूप से बंद है। दोनों कॉल सबसे संभावित टोकन चुनती हैं और केवल नए टोकन दिखाती हैं। चार अपडेट के बाद भी टेक्स्ट समान रह सकता है। चेकपॉइंट चुनने से पहले कई नए प्रॉम्प्ट और मूल्यांकन लॉस की तुलना करें।

## 7. बड़े प्रशिक्षण की तैयारी

- **केवल वेट के लिए INT8** में `base_model_precision` के विकल्प `int8-quanto`, `int8-torchao` और `int8-sdnq` हैं। पूरा बेस पहले GPU पर लोड करने से बचने के लिए `quantize_via` को `cpu` करें। अन्य विकल्प `pipeline` और `accelerator` हैं।
- **ऑफ़लोड** के लिए `musubi_blocks_to_swap` (1–39) या CUDA/ROCm पर `ramtorch` चुनें। दोनों n-gram तालिका CPU पर रखते हैं। Musubi पूरे ब्लॉक भेजता है। RamTorch प्रोजेक्शन भेजता है और पैक किए हुए एक्सपर्ट ऐक्सेलरेटर पर रखता है। तालिका और ट्रांसफ़र के लिए RAM रखें।
- **लंबे अनुक्रम** में खंडों में अटेंशन करने पर भी खर्च बढ़ता है। बैच आकार एक से शुरू करें। `kohaku-fa-auto` संगत CuTe कर्नेल चुनता है। समान आकारों के लिए `dynamo_backend: "inductor"` और `dynamo_use_regional_compilation: true` आज़माएँ। वॉर्मअप के बाद मापें।
- **कई GPU और कई नोड** का समर्थन निःशुल्क है। कंप्यूट की व्यवस्था आप करते हैं। डेटा पैरेललिज़्म के लिए [वितरित प्रशिक्षण गाइड](../DISTRIBUTED.hi.md) देखें। चुनी गई ऑफ़लोड सेटिंग के साथ हर प्रतिलिपि अपने डिवाइस पर आनी चाहिए। Qwen4 में FSDP समर्थित नहीं है।

## 8. Qwen4 प्रशिक्षण की तुलना

एक H100 80 GB, डिकोडर की सभी 40 लेयर, रैंक 16 की BF16 LoRA, बैच एक, 8,192 इनपुट टोकन, फ़्यूज़्ड AdamW और CPU पर स्थिर n-gram तालिका। दोनों में वही पहले से टोकन बनाए गए अनुक्रम थे। तालिका में दो वॉर्मअप के बाद सात चरणों की मध्यिका गति और वॉर्मअप सहित PyTorch की अधिकतम आवंटित मेमोरी है। (PyTorch 2.15.0+cu132, Transformers 5.27.1, PEFT 0.22.0, Unsloth Zoo 2026.12.9).

| ट्रेनर | Qwen4 कार्यप्रवाह | इनपुट टोकन/सेकंड | अधिकतम आवंटन |
| --- | --- | ---: | ---: |
| SimpleTuner | LoRA, LoKr, INT8, मूल्यांकन मेट्रिक और लाइव जवाब | 8,056 | 77.73 GiB |
| [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit) | अनुकूलित LoRA कर्नेल और प्रशिक्षण के लिए अलग 4-बिट चेकपॉइंट | 8,109 | 72.98 GiB |
| [TRL](https://huggingface.co/docs/trl/en/sft_trainer) | SFT और [Qwen4 async GRPO](https://huggingface.co/blog/qwen4) के लिए Python ट्रेनर | — | — |
| [Axolotl](https://docs.axolotl.ai/docs/models/qwen4.html) | टेक्स्ट और विज़न QLoRA के YAML उदाहरण | — | — |

SimpleTuner ने क्षेत्रीय कंपाइलेशन और स्वचालित CuTe चयन इस्तेमाल किया। Unsloth 2026.12.11 ने पुनर्गणना की। इस छोटे परीक्षण में Unsloth लगभग 0.7% तेज़ था और उसने 4.75 GiB कम मेमोरी ली। गति में लोडिंग, डेटा तैयारी, कंपाइलेशन वॉर्मअप, सहेजना और मूल्यांकन शामिल नहीं हैं। डैश का अर्थ है कि समान माप उपलब्ध नहीं है। इन आँकड़ों से अभिसरण या कुल समय का अनुमान नहीं लगाया जा सकता।

## 9. समस्या निवारण

| लक्षण | क्या जाँचें |
| --- | --- |
| रिकॉर्ड सीमा से लंबा है | बताई गई लाइन जाँचें। सीमा बढ़ाने से पहले टेक्स्ट छोटा करें या वीडियो फ़्रेम घटाएँ। |
| सुपरवाइज़्ड लक्ष्य नहीं हैं | जाँचें कि प्रॉम्प्ट के बाद असिस्टेंट का जवाब खाली न हो और संदेश सही क्रम में हों। |
| शुरू में मेमोरी कम है | पहले बेस वेट की जगह जाँचें। छोटा कॉन्टेक्स्ट लोडिंग के बाद ऐक्टिवेशन की मेमोरी बचाता है। |
| अडैप्टर लोड नहीं होता | दोनों PEFT फ़ाइलें, बेस रिविज़न और अडैप्टर का प्रकार जाँचें। LoKr का लोडर अलग है। |

[DATALOADER](../DATALOADER.hi.md) · [OPTIONS](../OPTIONS.hi.md) · [API](../api/TUTORIAL.hi.md)
