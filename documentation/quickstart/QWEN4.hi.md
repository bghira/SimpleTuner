# Qwen4 को दृश्य आगे बढ़ाना सिखाएँ

एक जुआरी को विरासत में वही दुकान मिले जहाँ उसने अपनी घड़ी गिरवी रखी थी, तो वह क्या करेगा? अंग्रेज़ी कथा साहित्य पर LoRA प्रशिक्षण से पहले और बाद में [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) को यही शुरुआत देंगे। एक ऐसी लेखिका के अंशों पर भी दोनों के पूर्वानुमान मापेंगे जिनकी रचनाएँ फ़ाइन-ट्यूनिंग से अलग रखी गई हैं।

**सुपरवाइज़्ड फ़ाइन-ट्यूनिंग** में जवाबों पर प्रशिक्षण होता है। **प्रीट्रेनिंग जारी रखने** के लिए कच्चा टेक्स्ट इस्तेमाल होता है। दोनों अगले टोकन का अनुमान लगाते हैं। SimpleTuner बेस मॉडल को स्थिर रखकर PEFT LoRA या LyCORIS LoKr अडैप्टर अपडेट करता है। यहाँ सभी वेट का प्रशिक्षण या शून्य से प्रीट्रेनिंग समर्थित नहीं है।

## 1. मेमोरी की योजना और इंस्टॉलेशन

[मॉडल](https://huggingface.co/blog/qwen4) में करीब 35 अरब मुख्य पैरामीटर और n-gram तालिका में 20.5 अरब पैरामीटर हैं। तय संस्करण के लिए लगभग 106 GiB डिस्क और कैश व चेकपॉइंट के लिए अतिरिक्त जगह रखें। इस उदाहरण में एक 80 GB H100 पर BF16 वेट, होस्ट RAM में फ़्रीज़ की गई तालिका और डिकोडर के एक ब्लॉक की स्वैपिंग इस्तेमाल होती है। लोड करने के लिए पर्याप्त RAM रखें। अन्य विकल्प अनुभाग 7 में हैं। [VRAM के हिसाब से एक GPU का कॉन्फ़िगरेशन चुनें](#vram-presets)।

ये कमांड Linux और CUDA 13.2 संगत ड्राइवर के लिए हैं। दूसरे प्लेटफ़ॉर्म के लिए [इंस्टॉलेशन](../INSTALL.hi.md) देखें। बाकी कमांड रिपॉज़िटरी की मूल डायरेक्टरी से चलाएँ।

```bash
git clone https://github.com/bghira/SimpleTuner.git
cd SimpleTuner
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[cuda]' --extra-index-url https://download.pytorch.org/whl/cu132
simpletuner text inspect --help
```

`trust_remote_code` चालू करने से पहले मॉडल का कोड जाँचें। निरीक्षण में भी टोकनाइज़र और प्रोसेसर चलते हैं। डिफ़ॉल्ट Hub ID के लिए SimpleTuner एक निश्चित रिविज़न इस्तेमाल करता है। इन्फ़रेंस में भी वही रखें।

## 2. अध्यायों से लेखन के उदाहरण बनाएँ

[Fundgrube](https://huggingface.co/datasets/schneewolflabs/fundgrube) में Project Gutenberg की 25 कृतियों के 884 अध्याय हैं जिन्हें अमेरिका में सार्वजनिक डोमेन में माना गया है। अपने क्षेत्र के नियम देखें और पुराने शब्दों व रूढ़ियों के लिए सामग्री जाँचें। स्क्रिप्ट तय संस्करण लेती है, सीड 42 से अध्यायों को मिलाती है और जॉर्ज एलियट की रचनाएँ मूल्यांकन के लिए रखती है। इसे नई डायरेक्टरी में एक बार चलाएँ।

```bash
mkdir -p config/qwen4
python scripts/datasets/qwen4_prose.py
```

छोटे उदाहरण में अध्याय के अंतिम 100–180 शब्द पूरे अनुच्छेदों में उत्तर बनते हैं और ठीक पहले के अधिकतम दो अनुच्छेद संदर्भ देते हैं। `scenes.jsonl` की एक पंक्ति पढ़कर देखें कि उत्तर उसी शैली में दृश्य आगे बढ़ाता है या नहीं।

```bash
simpletuner text inspect data/qwen4/train --trust-remote-code --context-length 1024
simpletuner text inspect data/qwen4/dev --trust-remote-code --context-length 1024
```

गिनती में चैट टेम्पलेट और अंत का चिह्न शामिल हैं। लॉस में केवल उत्तर और उसका अंतिम चिह्न गिने जाते हैं। लंबे उदाहरण अनुभाग 7 के अलग अभ्यास के लिए हैं।

| सेट | दृश्य | कुल टोकन | पर्यवेक्षित | अधिकतम |
| --- | ---: | ---: | ---: | ---: |
| `train` | 128 | 47,381 | 21,448 | 605 |
| `dev` | 12 | 4,431 | 2,035 | 511 |
| `long` | 8 | 75,452 | 1,283 | 10,608 |

### प्रशिक्षण के टोकन चुनें

उदाहरणों की जगह JSONL, JSON ऐरे, हेडर और स्ट्रिंग फ़ील्ड वाली CSV या Parquet ले सकते हैं। एक फ़ाइल चुनने के लिए `record_file` में सापेक्ष पथ दें। नेस्टेड बातचीत की संरचना बनाए रखें।

```jsonl
{"text":"By four o'clock there were three men in the queue, and none of them would admit to being first."}
{"prompt":"Give the dog a reason to distrust the postman.","completion":"The postman had been wearing Father's boots since Tuesday."}
{"messages":[{"role":"system","content":"Write in first person."},{"role":"user","content":"Open a story in a lost property office."},{"role":"assistant","content":"On my third day at the counter a woman came in to claim me."}]}
{"instruction":"Replace the abstract emotion with an action.","input":"He was nervous about the interview.","output":"He wiped his palm on his trousers before he shook her hand."}
{"conversations":[{"from":"human","value":"Cut the filler from 'It was at that moment that the bell rang.'"},{"from":"gpt","value":"The bell rang."}]}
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

### संपादन से एक प्रशिक्षण उदाहरण बनाएँ

बेस मॉडल से मसौदा लिखवाएँ, कोई ठोस कमी बताएँ, संपादन का निर्देश दें और स्वीकृत संशोधन सहेजें। यहाँ मसौदा भावना का नाम लेता है और संशोधित पाठ दुकानदार के काम से उसे दिखाता है। संपादन के अनुरोध तक की पूरी बातचीत `prompt` में और सहायक का सिर्फ़ अंतिम उत्तर `completion` में रखें।

```jsonl
{"prompt": [{"role": "user", "content": "Show that the grocer knows Ada is short of money."}, {"role": "assistant", "content": "A wave of empathy washed over him as he sensed her unspoken struggle."}, {"role": "user", "content": "Keep the two people and the shop. Let him help without embarrassing her."}], "completion": [{"role": "assistant", "content": "Ada counted the coppers a third time. “You’ve forgotten the deposit on the jar,” said Mr Bell.\n\n“I didn’t bring a jar.”\n\nHe tipped his pencils onto the counter. “What do you call that, then?”"}]}
```

इंस्पेक्टर 128 में से 50 टोकन पर प्रशिक्षण दिखाता है। एक ही `messages` सूची रखने पर मॉडल कमज़ोर मसौदा भी सीखेगा। इन उदाहरणों को अध्यायों के प्रयोग से अलग रखें। एक दृश्य के सभी संशोधन उसी सेट में रखें और मूल्यांकन के प्रॉम्प्ट प्रशिक्षण में न डालें।

अपने उदाहरण बनाने के लिए `model.disable_adapter()` के अंदर अनुभाग 6 के `reply` को कोई नई शुरुआत दें। मसौदा जस का तस रखें। संपादक से निर्देश और अंतिम पाठ लिखवाएँ। हर बातचीत को JSONL की एक पंक्ति में सहेजें और प्रशिक्षण से पहले नया फ़ोल्डर जाँचें।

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
  "attention_mechanism": "kohaku-fa-auto",
  "tokenizer_max_length": 1024,
  "train_batch_size": 1,
  "gradient_accumulation_steps": 1,
  "optimizer": "torch-adamw",
  "learning_rate": 0.00002,
  "lr_scheduler": "constant",
  "lr_warmup_steps": 0,
  "num_train_epochs": 0,
  "max_train_steps": 128,
  "checkpoint_step_interval": 64,
  "eval_dataset_id": [
    "dev"
  ],
  "evaluation_type": "text",
  "eval_steps_interval": 64,
  "num_eval_images": 12,
  "validation_prompt": "Continue this scene in the same voice for about 120 words. Return only the continuation.\n\nWhen Aunt May died she left me the pawnshop, on condition that I should give up gambling. I went down on the Monday to see what the place was worth, and the first thing I saw in the window was my watch.",
  "validation_step_interval": 128,
  "validation_num_inference_steps": 256,
  "validation_preview": true,
  "validation_preview_steps": 1,
  "seed": 42,
  "tracker_project_name": "qwen4-prose",
  "report_to": "none",
  "musubi_blocks_to_swap": 1
}
```

रैंक और अल्फ़ा 16 के साथ भाषा डिकोडर के अटेंशन प्रोजेक्शन का प्रशिक्षण होता है। विज़न एनकोडर स्थिर रहता है। LoKr के लिए [LyCORIS सेटिंग](../OPTIONS.hi.md) और उसका अलग वेट प्रारूप इस्तेमाल करें।

एक GPU पर सभी 128 दृश्य एक बार पढ़े जाते हैं। एपॉक के अनुसार प्रशिक्षण के लिए `max_train_steps` को 0 और `num_train_epochs` को धनात्मक संख्या पर सेट करें। हर प्रयोग के लिए अलग आउटपुट डायरेक्टरी बनाएँ।

डिफ़ॉल्ट `kohaku-fa-auto` H100 पर ट्रेनिंग के दौरान समर्थित ऑपरेशन के लिए KohakuFA-CuTe और वैलिडेशन प्रीव्यू के लिए PyTorch का मूल SDPA इस्तेमाल करता है। दोनों चरणों में Kohaku अनिवार्य करने के लिए `attention_mechanism` को `kohaku-fa` पर सेट करें। खंड 6 की अलग स्क्रिप्ट दोनों मॉडलों के लिए मूल SDPA इस्तेमाल करती है।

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

चरण 64 और 128 पर चेकपॉइंट और मूल्यांकन मिलते हैं। लॉस बताता है कि मॉडल संदर्भ उत्तर का एक-एक टोकन कितनी अच्छी तरह अनुमानित करता है। स्वतंत्र लेखन में वह अपने ही शब्दों को संदर्भ बनाता है।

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

दोनों PEFT फ़ाइलें `output/qwen4/` (`adapter_config.json`, `adapter_model.safetensors`) में साथ रखें। प्रशिक्षण के बाद GPU खाली होने पर इसे `infer_qwen4.py` के रूप में सहेजें। फ़्रीज़ की गई तालिका CPU पर और बाकी वेट एक GPU पर रहते हैं।

```python
import json
import math
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from peft import PeftModel

from simpletuner.helpers.data_backend.records import parse_record
from simpletuner.helpers.models.qwen4.memory import offload_ngram_tables
from simpletuner.helpers.models.qwen4.model import REPO, REVISION, encode_record, load_processor
from simpletuner.helpers.models.qwen4.training import Qwen4TrainingModel
from simpletuner.helpers.training.evaluation import TextModelEvaluator

source = Path(snapshot_download(REPO, revision=REVISION))
processor, encoder = load_processor(source)
tokenizer = processor.tokenizer
base = Qwen4TrainingModel.from_pretrained(
    source, dtype=torch.bfloat16, attn_implementation="sdpa", use_kernels=False
)
offload_ngram_tables(base.model.language_model.layers)
model = PeftModel.from_pretrained(base.to("cuda"), "output/qwen4").eval()

prompt = json.loads(Path("config/qwen4/config.json").read_text())["validation_prompt"]
instruction = prompt.split("\n\n", 1)[0]
prompts = [
    prompt,
    instruction + "\n\nThe ferry was a penny each way, a fact which Mr Bell explained to his passengers "
    "twice a day for thirty years. On Thursday a woman paid him a shilling and asked him to keep the "
    "change until she came back.",
    instruction + "\n\nBy the time the last train went through, Nell had darned the same sock twice. "
    "Across the table her brother was still reading the telegram upside down.",
]
dev = Path("data/qwen4/dev/scenes.jsonl")


@torch.inference_mode()
def evaluate():
    evaluator = TextModelEvaluator()
    loss_sum = count = correct = 0
    for line in dev.read_text(encoding="utf-8").splitlines():
        record = parse_record(line, kind="text", root=dev.parent)
        row = encode_record(record, encoder, processor, 1024)
        loss, hits = model(**{k: v.to("cuda") for k, v in row.items()}, evaluator=evaluator)
        loss_sum += loss.item()
        count += row["labels"][:, 1:].ne(-100).sum().item()
        correct += hits.item()
    print(count, loss_sum / count, math.exp(loss_sum / count), correct / count)


@torch.inference_mode()
def reply(text):
    ids = encoder.render_tokens(
        [{"role": "user", "content": text}], add_generation_prompt=True, reasoning_effort="off"
    )
    x = torch.tensor([ids], device="cuda")
    sequence = model.generate(
        input_ids=x,
        attention_mask=torch.ones_like(x),
        do_sample=False,
        max_new_tokens=256,
        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
    )
    return tokenizer.decode(sequence[0, x.shape[1]:].tolist(), skip_special_tokens=True)


with model.disable_adapter():
    print("Base")
    evaluate()
    for opening in prompts:
        print(reply(opening))
print("LoRA")
evaluate()
for opening in prompts:
    print(reply(opening))
```

```bash
python infer_qwen4.py
```

पहली बार अडैप्टर बंद रहता है। दोनों बार ग्रीडी डिकोडिंग की सीमा 256 टोकन है। हर पंक्ति में पर्यवेक्षित टोकन, लॉस, परप्लेक्सिटी और सटीकता हैं। पाठ का मिलान `output/qwen4/validation_text/` से करें।

मॉडल के नाम छिपाकर दोनों उत्तर ज़ोर से पढ़ें। क्या कथाकार की आवाज़ शुरुआत जैसी है? क्या घड़ी और विरासत की शर्त आगे की घटनाओं पर असर डालती हैं? उन वाक्यों पर निशान लगाएँ जो किसी असंबंधित कहानी में भी ज्यों के त्यों चल सकते हैं। एलियट के अंशों पर कम लॉस उस पाठ से बेहतर मेल दिखाता है। अंत का चुनाव पाठक को करना है।

### एक H100 पर हुए बदलाव

प्रशिक्षण से पहले तीन शुरुआत तय की गईं। यहाँ कॉन्फ़िगरेशन वाली पहली शुरुआत के दोनों पूरे उत्तर हैं। माप निर्यात किए गए अडैप्टर को उसी फ़्रीज़ किए हुए मॉडल पर चालू और बंद करके लिए गए हैं।

| मॉडल | लॉस | परप्लेक्सिटी | टोकन सटीकता |
| --- | ---: | ---: | ---: |
| बेस | 3.3727 | 29.16 | 40.20% |
| 64 × `1e-4` | 2.7464 | 15.59 | 43.10% |
| 128 × `1e-4` | 2.7089 | 15.01 | 43.69% |
| 128 × `2e-5` | 2.8416 | 17.14 | 42.16% |

एलियट को इस फ़ाइन-ट्यूनिंग से अलग रखा था। संभव है कि Qwen4 ने ये पुस्तकें प्रीट्रेनिंग में देखी हों। ये परिणाम एक सीड और अंग्रेज़ी गद्य की एक ख़ास शैली तक सीमित हैं।

**बेस**

> It was the one I'd wagered to Joe Bonnington in January and lost, and I stood there a moment, feeling the old heat crawl up the back of my neck. The ticket in the glass said it had been pawned that same morning. Which meant either Bonnington had moved fast, or— I turned the idea over carefully, the way you do when you don't want to look a gift horse in the mouth. Maybe somebody had found it fair and square. Maybe Aunt May had known. I bought it back for eleven shillings, which was robbery, and walked out with it ticking against my palm like a second heart. Outside, the street smelled of wet stone and coal smoke. I had a shop now, and a watch, and no intention of giving up gambling.

**128 अपडेट के बाद · `2e-5`**

> I hadn't seen it in three years. I'd pawned it in Atlantic City, the night I'd lost the car and the ring and the coat off my back. It was a good watch, too—Elgin, gold-filled, worth more than anything else in the window by a long shot. I stood there on the sidewalk and stared at it through the glass, and a man on a bench beside me lighting a cigarette said, "You want it, son?" I said I did. He said, "Then go in and buy it." I said I had no money. He said, "Then you'd better go in and sell something." I had nothing to sell. He looked at me a long time, and then he reached into his pocket and put a dollar on the ledge between us, and walked away before I could say a word.

मुझे LoRA का खरीदने और बेचने वाला संवाद अधिक पसंद है। “Elgin, gold-filled” वह बारीकी है जो गिरवी का सामान लेने वाले को दिखेगी। बेस मॉडल ने “ticking against my palm like a second heart” जैसी परिचित उपमा दी, पर उसकी अंतिम पंक्ति आंटी मे से किए वादे पर अधिक सीधे लौटती है। `1e-4` पर दोनों चेकपॉइंट ने एलियट के पाठ पर बेहतर अंक पाए, फिर भी ग्रीडी डिकोडिंग में तीनों शुरुआत पर दोहराव आया। `2e-5` पर घड़ी का दृश्य सुसंगत रहा। चेकपॉइंट चुनते समय इन अंतरों पर ध्यान दें।

हर पंक्ति में अपडेट की संख्या और लर्निंग रेट हैं। एक H100 पर BF16, Transformers 5.27.1, Flash Linear Attention 0.6.2 और Hopper के लिए संकलित causal-conv1d 1.7.0 से अडैप्टर दोबारा लोड किए। ट्रेनर के मिश्रित प्रिसीजन वाले पूर्वावलोकन और स्वतंत्र अनुमान में पाठ अलग था। दोनों संस्करण एक ही अनुमान प्रक्रिया में जाँचें। कम दर पर बाकी दो उदाहरणों में भी दोहराव का चक्र नहीं आया, पर तार वाली कहानी ने शुरुआत दोहराई और मोज़ा किसके हाथ में था यह गड़बड़ा गया।

हमने H100 पर `kohaku-fa` के साथ `2e-5` वाला प्रयोग दोहराया। एक्सपोर्ट किए गए सभी 200 LoRA टेंसर ऑटोमैटिक मोड के परिणाम से बिट दर बिट मिले, फिर भी ट्रेनर ने गिरवी की दुकान के दृश्य के अलग प्रीव्यू बनाए। लेखन की तुलना के लिए इन्फ़रेंस बैकएंड एक ही रखें।

दोनों मॉडलों की तुलना KohakuFA-CuTe के सख्त मोड में करने के लिए `infer_qwen4.py` में `with model.disable_adapter():` से ठीक पहले यह कोड जोड़ें। स्क्रिप्ट को नई प्रक्रिया में चलाएँ। सेटिंग दोनों बार लागू होगी।

```python
from types import SimpleNamespace

from simpletuner.helpers.training.attention_backend import AttentionBackendController, AttentionPhase

cfg = SimpleNamespace(attention_mechanism="kohaku-fa", model_family="qwen4")
AttentionBackendController.apply(cfg, AttentionPhase.EVAL)
```

दोनों के लिए Kohaku इस्तेमाल करने पर परप्लेक्सिटी 29.25 से घटकर 17.13 हो गई। इस बार मुझे बेस मॉडल का गिरवी की दुकान वाला दृश्य ज़्यादा पसंद आया। कथावाचक को आंट मे के बहीखाते में अपने नाम की 43 प्रविष्टियाँ मिलीं। LoRA के संस्करण में कथावाचक ने खुद को मृत बताया और अंत में आंट मे का एक नोट मिला जिसमें उन्होंने लिखा था कि वे अभी ज़िंदा हैं। दोनों बैकएंड पर लॉस घटा, लेकिन कहानी की मेरी पसंद बदल गई।

## 7. बड़े प्रशिक्षण की तैयारी

### पूरे अध्याय के साथ आज़माएँ

सिर्फ़ सीमा बढ़ाने से उदाहरण नहीं बदलते। यहाँ हर प्रॉम्प्ट में उत्तर के लिए रखे गए अंत से पहले का पूरा अध्याय है। 8,192 टोकन पर सात रिकॉर्ड सीमा पार करते हैं। 16,384 पर सभी आठ समा जाते हैं। सबसे लंबा 10,608 टोकन का है। 75,452 में सिर्फ़ 1,283 टोकन लक्ष्य हैं। संदर्भ पढ़ने का खर्च भी गिनें।

```bash
simpletuner text inspect data/qwen4/long --trust-remote-code --context-length 16384
```

प्रशिक्षण पूरा होने पर पहला सर्वर रोकें। अलग योजना और आउटपुट डायरेक्टरी बनाने के लिए रिपॉज़िटरी की मूल डायरेक्टरी से यह एक बार चलाएँ। छोटे रन का चेकपॉइंट लिए बिना बेस मॉडल से शुरू करें। बैच एक रखें और ग्रेडिएंट चेकपॉइंटिंग चालू रखें।

```bash
python - <<'PY'
import json
from pathlib import Path

src = Path("config/qwen4")
dst = Path("config/qwen4-long")
dst.mkdir()
plan = json.loads((src / "multidatabackend.json").read_text())
plan[0]["instance_data_dir"] = "data/qwen4/long"
(dst / "multidatabackend.json").write_text(json.dumps(plan, indent=2))

cfg = json.loads((src / "config.json").read_text())
cfg.update(
    data_backend_config="config/qwen4-long/multidatabackend.json",
    output_dir="output/qwen4-long",
    tokenizer_max_length=16384,
    musubi_blocks_to_swap=12,
    learning_rate=0.0001,
    max_train_steps=8,
    checkpoint_step_interval=8,
    eval_steps_interval=8,
    validation_step_interval=8,
)
del cfg["validation_prompt"]
cfg["validation_preview"] = False
(dst / "config.json").write_text(json.dumps(cfg, indent=2))
PY
simpletuner server --port 8001 --env qwen4-long
```

एक 80 GB H100 पर 12 ब्लॉक स्वैप करके और `learning_rate` को `0.0001` रखकर सभी आठ उदाहरण चलाए। `checkpoint-8` सहेजा गया और 2,035 मूल्यांकन टोकन पर परप्लेक्सिटी 23.52 रही।

मूल्यांकन अभी भी छोटे संदर्भ पर है। दूर की बात याद रखने की क्षमता जाँचने के लिए कुछ और अध्याय अलग रखें, शुरुआत में एक तथ्य दें और उसी पर निर्भर अंत लिखें। उसी अंत को पूरे संदर्भ और सिर्फ़ अंतिम दो अनुच्छेदों के साथ स्कोर करें। 32K के लिए एक ही पुस्तक के लगातार अध्याय क्रम में जोड़ें, फिर अंत अलग करें। `--context-length 32768` से जाँचें और `tokenizer_max_length` भी उतना रखें। आगे बढ़ने से पहले सबसे लंबे रिकॉर्ड पर मेमोरी जाँचें।

### मेमोरी और गति के अन्य विकल्प

- **केवल वेट के लिए INT8** में `base_model_precision` के विकल्प `int8-quanto`, `int8-torchao` और `int8-sdnq` हैं। पूरा बेस पहले GPU पर लोड करने से बचने के लिए `quantize_via` को `cpu` करें। अन्य विकल्प `pipeline` और `accelerator` हैं।
- **ऑफ़लोड** के लिए `musubi_blocks_to_swap` (1–39) या CUDA/ROCm पर `ramtorch` चुनें। दोनों n-gram तालिका CPU पर रखते हैं। Musubi पूरे ब्लॉक भेजता है। RamTorch प्रोजेक्शन भेजता है और पैक किए हुए एक्सपर्ट ऐक्सेलरेटर पर रखता है। तालिका और ट्रांसफ़र के लिए RAM रखें।
- **लंबे अनुक्रम** में खंडों में अटेंशन करने पर भी खर्च बढ़ता है। बैच आकार एक से शुरू करें। `kohaku-fa-auto` संगत CuTe कर्नेल चुनता है। समान आकारों के लिए `dynamo_backend: "inductor"` और `dynamo_use_regional_compilation: true` आज़माएँ। वॉर्मअप के बाद मापें।
- **कई GPU और कई नोड** का समर्थन निःशुल्क है। कंप्यूट की व्यवस्था आप करते हैं। डेटा पैरेललिज़्म के लिए [वितरित प्रशिक्षण गाइड](../DISTRIBUTED.hi.md) देखें। चुनी गई ऑफ़लोड सेटिंग के साथ हर प्रतिलिपि अपने डिवाइस पर आनी चाहिए। Qwen4 में FSDP समर्थित नहीं है।

**कॉन्टेक्स्ट पैरेललिज़्म** एक लंबे रिकॉर्ड को कई GPU पर बाँटता है। दो GPU के लिए Hardware में **Context Parallel Size** को `2` पर सेट करें और **Context Parallel Rotation** को `allgather` पर रहने दें। चार GPU के साथ आकार `2` रखने पर दो स्वतंत्र बैच प्रशिक्षित होते हैं। हर रिकॉर्ड को चार भागों में बाँटने के लिए `4` चुनें। प्रक्रिया संख्या और रिकरेंट अटेंशन में की और वैल्यू हेड की संख्याएँ इस आकार से पूरी तरह विभाजित होनी चाहिए।

```json
{
  "context_parallel_size": 2,
  "context_parallel_comm_strategy": "allgather"
}
```

`attention_mechanism` को `kohaku-fa-auto` पर रखें। इस मोड में नेटिव SDPA इस्तेमाल होता है। हर GPU पर मॉडल के वज़न की एक प्रति रहती है। मूल्यांकन और जनरेशन एक GPU पर चलते हैं, इसलिए जाँचें कि सबसे लंबा वैलिडेशन उदाहरण उस पर फ़िट हो। प्रशिक्षण फिर से शुरू करते समय वही टोपोलॉजी रखें।

Qwen4 के प्रशिक्षण में एक GPU पर भी CUDA के BF16 मैट्रिक्स गुणन के दौरान split-K बंद रहता है और योग पूरी परिशुद्धता से निकाला जाता है। इससे अलग-अलग डिवाइस पर अनुक्रम की लंबाई बदलने से विशेषज्ञों के चयन में होने वाले बदलाव कम होते हैं। फिर भी, टोपोलॉजी बदलने पर किसी टोकन को संसाधित करने वाले विशेषज्ञ और अडैप्टर के अपडेट बदल सकते हैं।

<a id="performance-tuning"></a>

## 8. प्रदर्शन ट्यूनिंग

**सबसे लंबे प्रशिक्षण उदाहरण से शुरू करें और बैच आकार 1 रखें।** अगर वह एक GPU पर समा जाए, तो एक साथ ज़्यादा उदाहरण संसाधित करने के लिए डेटा पैरेललिज़्म (DDP) इस्तेमाल करें। अगर एक ही अनुक्रम को ज़्यादा मेमोरी चाहिए, तो उसे कॉन्टेक्स्ट पैरेललिज़्म (CP) से बाँटें। टेंसर के आकार स्थिर होने पर रीजनल कम्पाइलेशन आज़माएँ।

<a id="vram-presets"></a>

<details markdown="1">
<summary>128 दृश्यों के लिए एक GPU चुनें (24–141 GB)</summary>

खंड 4 का मूल कॉन्फ़िगरेशन इस्तेमाल करें। बैच साइज़ 1, रैंक 16, BF16 गणना और 1,024 टोकन की सीमा बनाए रखें। सबसे लंबे दृश्य में 605 टोकन हैं। पूरे अध्यायों के लिए खंड 7 देखें।

- **24 और 32 GB** · `24g` या `32g` से शुरू करें। RTX 3090, 4090 और 5090 पर लगभग समान VRAM में ब्लॉक स्वैपिंग के साथ BF16 की गति कम ब्लॉक स्वैप करने वाले INT8 की लगभग चार गुना थी।
- **48 GB** · BF16 वेट बनाए रखने के लिए `48g` चुनें। `48g-int8` में डिकोडर GPU पर रहा। अपडेट का समय L40S पर आधा और RTX A6000 पर एक तिहाई हो गया। प्रिसिज़न चुनने से पहले होल्ड-आउट डेटा पर लॉस जाँचें।
- **80 और 141 GB** · `80g` में n-gram तालिका CPU पर रहती है और ऐक्टिवेशन चेकपॉइंटिंग चालू रहती है। H200 पर `141g` पूरे मॉडल को GPU पर रखता है और ऐक्टिवेशन चेकपॉइंटिंग बंद करता है।

वेट और ट्रांसफ़र बफ़र के लिए **होस्ट RAM** रखें। 4090 पर कंटेनर ने केवल अनाम और साझा मेमोरी में `24g` के साथ 93 GiB और `24g-int8` के साथ 74 GiB इस्तेमाल किए। फ़ाइल कैश और ऑपरेटिंग सिस्टम के लिए और जगह रखें। दोनों पूरा 106 GiB चेकपॉइंट डाउनलोड करते हैं।

`profile` में प्रीसेट चुनें। अलग कॉन्फ़िगरेशन बनाने के लिए रिपॉज़िटरी की रूट डायरेक्टरी से कमांड एक बार चलाएँ। यह खंड 3 की डेटा फ़ाइल इस्तेमाल करता है। 48 GB तक के कार्ड पर होल्ड-आउट मूल्यांकन चालू रहता है और 256 टोकन का प्रीव्यू हट जाता है। हर नए टोकन के लिए वेट स्वैप करने में अधिकांश समय जा सकता है। खंड 6 की इन्फ़रेंस स्क्रिप्ट के लिए अब भी BF16 डिकोडर की जगह चाहिए।

```bash
profile=48g-int8
python - "$profile" <<'PY' &&
from pathlib import Path
import json
import sys

profile = sys.argv[1]
table = dict(musubi_blocks_to_swap=0, ramtorch=True, ramtorch_transformer_percent=0)
int8 = dict(base_model_precision="int8-torchao", quantize_via="pipeline")
profiles = {
    "24g": dict(musubi_blocks_to_swap=32),
    "24g-int8": dict(musubi_blocks_to_swap=28, **int8),
    "32g": dict(musubi_blocks_to_swap=27),
    "32g-int8": dict(musubi_blocks_to_swap=18, **int8),
    "48g": dict(musubi_blocks_to_swap=18),
    "48g-int8": {**table, **int8},
    "80g": table,
    "141g": dict(musubi_blocks_to_swap=0, gradient_checkpointing=False),
}
cfg = json.loads(Path("config/qwen4/config.json").read_text())
cfg.update(profiles[profile])
if profile.startswith(("24g", "32g", "48g")):
    cfg.pop("validation_prompt")
    cfg["validation_preview"] = False
cfg["output_dir"] = "output/qwen4-" + profile
dest = Path("config/qwen4-" + profile)
dest.mkdir()
(dest / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
PY
simpletuner server --port 8001 --env "qwen4-$profile"
```

खंड 6 में केवल `PeftModel.from_pretrained` के अडैप्टर का पथ बदलकर `output/qwen4-<profile>` करें। प्रॉम्प्ट की मूल फ़ाइल रखें।

</details>

<details markdown="1">
<summary>एक GPU पर समय और मेमोरी की तुलना करें</summary>

`kohaku-fa-auto` के साथ एक ही क्रम में शफ़ल किए गए दृश्यों पर ऑप्टिमाइज़र अपडेट 3–12 का औसत समय लिया। कम समय का मतलब तेज़ गति है। हर रन में हर 0.5 सेकंड पर VRAM नापी। क्षणिक अधिकतम उपयोग इससे ज़्यादा हो सकता है। होस्ट मेमोरी और PCIe की गति अलग होती हैं, इसलिए एक ही GPU की पंक्तियों की तुलना करें। 12 स्टेप के परीक्षण मेमोरी और गति जाँचते हैं। यहाँ पूरे 128 दृश्यों का ट्यूटोरियल केवल H100 और H200 पर पूरा किया गया।

प्रिसिज़न के बाद वाली संख्या `musubi_blocks_to_swap` है। एक भी ब्लॉक स्वैप करने पर 38.15 GiB की n-gram तालिका भी होस्ट RAM में चली जाती है। **†** वाले रन में `gradient_checkpointing: false` था। बाकी सभी में चेकपॉइंटिंग चालू थी।

**CPU** वाली पंक्तियों में सिर्फ़ n-gram तालिका CPU पर रहती है (`ramtorch: true`, `ramtorch_transformer_percent: 0`, शून्य ब्लॉक स्वैप)। INT8 के लिए `int8-torchao` और `quantize_via: "pipeline"` इस्तेमाल होते हैं। यहाँ Qwen4 में BF16 और केवल वेट के लिए INT8 उपलब्ध हैं। GPU के समर्थन के बावजूद FP8 और NVFP4 उपलब्ध नहीं हैं।

| GPU | वेट · ब्लॉक | सेकंड/अपडेट | अधिकतम GiB |
| --- | --- | ---: | ---: |
| 3090 · 24 GB | BF16 · 32 | 16.696 | 18.61 |
| 3090 · 24 GB | INT8 · 28 | 63.266 | 18.67 |
| 4090 · 24 GB | BF16 · 32 | 10.365 | 18.76 |
| 4090 · 24 GB | BF16 · 30 | 9.839 | 21.92 |
| 4090 · 24 GB | INT8 · 28 | 39.739 | 18.82 |
| 5090 · 32 GB | BF16 · 32 | 5.437 | 19.02 |
| 5090 · 32 GB | BF16 · 27 | 4.752 | 26.93 |
| 5090 · 32 GB | BF16 · 25 | 4.499 | 30.10 |
| 5090 · 32 GB | INT8 · 18 | 18.958 | 27.04 |
| RTX A6000 · 48 GB | BF16 · 18 | 14.875 | 40.75 |
| RTX A6000 · 48 GB | BF16 · 23 | 18.594 | 32.84 |
| RTX A6000 · 48 GB | INT8 · 0 (CPU) | 4.927 | 40.17 |
| L40S · 48 GB | BF16 · 18 | 5.823 | 40.93 |
| L40S · 48 GB | INT8 · 9 | 11.482 | 33.98 |
| L40S · 48 GB | INT8 · 4 | 6.731 | 37.96 |
| L40S · 48 GB | INT8 · 0 (CPU) | 2.904 | 40.35 |
| A100 PCIe · 80 GB | BF16 · 1 | 1.798 | 67.64 |
| A100 PCIe · 80 GB | BF16 · 0 (CPU) | 1.263 | 67.78 |
| A100 PCIe · 80 GB | BF16 · 0 (CPU) † | 0.804 | 79.17 |
| H100 · 80 GB | BF16 · 1 | 0.732 | 67.95 |
| H100 · 80 GB | BF16 · 0 (CPU) | 0.580 | 68.01 |
| H100 · 80 GB | BF16 · 0 (CPU) † | 0.356 | 79.17 |
| H200 · 141 GB | BF16 · 0 | 0.517 | 106.15 |
| H200 · 141 GB | BF16 · 0 † | 0.334 | 117.56 |

24 और 32 GB कार्ड पर BF16 प्रीसेट लगभग 5 GiB खाली रखते हैं। अगर सबसे लंबा दृश्य और मूल्यांकन दोनों मेमोरी में आ जाएँ तो `musubi_blocks_to_swap` को 4090 पर 30 या 5090 पर 25 करके देखें। इससे हर अपडेट में लगभग 5% समय बचा लेकिन केवल लगभग 2 GiB जगह खाली रही।

INT8 के लिए शुरुआत में अतिरिक्त समय लगता है। RTX A6000 पर लोडिंग, क्वांटाइज़ेशन, सेव और मूल्यांकन सहित 12 अपडेट में `48g-int8` के साथ **393 सेकंड** और `48g` के साथ **381 सेकंड** लगे। लंबे रन में INT8 के तेज़ अपडेट का फ़ायदा अधिक मिलता है।

**80 GB पर ऐक्टिवेशन चेकपॉइंटिंग चालू रखें।** इसे बंद करने पर A100 और H100 के छोटे परीक्षणों में अधिकतम 79.17 GiB लगे। H100 पर पूरा रन दो अपडेट के बाद cuBLASLt त्रुटि से रुक गया। चेकपॉइंटिंग चालू रखने और केवल n-gram तालिका CPU पर रखने से `80g` ने 162 सेकंड में रन पूरा किया। औसत समय 0.550 सेकंड प्रति अपडेट और अधिकतम उपयोग 68.13 GiB था।

H200 पर सभी वेट GPU में रखकर ऐक्टिवेशन चेकपॉइंटिंग बंद करने पर 12 स्टेप के परीक्षण में हर अपडेट का समय 0.517 से घटकर 0.334 सेकंड हुआ। वेट पहले से डाउनलोड थे। सर्वर शुरू करने से लेकर 128 अपडेट, मूल्यांकन और प्रीव्यू तक कुल 135 सेकंड लगे। अधिकतम उपयोग 118.90 GiB था। ज़्यादा मेमोरी वाले कार्ड पर यही सेटिंग आज़माएँ और लंबे अनुक्रमों पर दोबारा मापें। यहाँ B200 और B300 नहीं जाँचे गए।

</details>

<details markdown="1">
<summary>एक ही H100 पर पूरे ट्यूटोरियल रन की तुलना करें</summary>

हमने प्रदर्शन में बदलाव से पहले और बाद में उसी H100 80 GB पर खंड 4 और 7 दोहराए। दोनों में सीड 42, रैंक 16, `kohaku-fa-auto` और तय संस्करण के वेट रखे। ट्रेनर के समय से पहले दो अपडेट और बीच में सेव व मूल्यांकन के बाद का अपडेट 65 हटाया। ट्रेनर ने उन्हीं 2,035 होल्ड-आउट टोकन पर पर्प्लेक्सिटी मापी।

[`bf967fa3f`](https://github.com/bghira/SimpleTuner/commit/bf967fa3fcca3593d9ae91c9564bf8d4e7fcd0c9) → [`b2cb9c84e`](https://github.com/bghira/SimpleTuner/commit/b2cb9c84ebdf294124787e34f06d46e191f50008) · PyTorch 2.15.0+cu132 · Transformers 5.27.1 · TorchAO 0.18.0 · Triton 3.9.0

| रन | अपडेट | सेकंड/अपडेट | अधिकतम GiB | डेव पर्प्लेक्सिटी |
| --- | --- | ---: | ---: | ---: |
| दृश्य · पहले | 128 | 0.889 | 67.98 | 17.14 |
| दृश्य · बाद में | 128 | 0.702 | 67.95 | 17.07 |
| अध्याय · पहले | 8 | 12.998 | 69.88 | 22.95 |
| अध्याय · बाद में | 8 | 5.800 | 69.63 | 23.15 |

सर्वर चालू होने से लेकर रन पूरा होने तक चेकपॉइंट, मूल्यांकन और प्रीव्यू समेत दृश्यों में पहले 265 सेकंड और बाद में 230 सेकंड लगे। कैश तैयार होने पर मूल कोड दोबारा चलाने में 247 सेकंड लगे। अध्यायों में पहले 197 सेकंड और बाद में 140 सेकंड लगे। इसमें मॉडल डाउनलोड का समय शामिल नहीं है।

128 दृश्यों पर हर अपडेट में **21% कम समय** लगा। आठ पूरे अध्यायों पर वही GPU **2.24 गुना तेज़** था। पर्प्लेक्सिटी के बदलाव विपरीत दिशाओं में थे। एक सीड और छोटे होल्ड-आउट सेट से लेखन की गुणवत्ता में सुधार साबित नहीं होता।

हमने खंड 6 की SDPA स्क्रिप्ट से दोनों दृश्य अडैप्टर फिर से लोड किए। तीनों प्रॉम्प्ट पर बेस मॉडल के जवाब दोनों बार एक जैसे थे। तार वाले दृश्य में पुराने अडैप्टर ने शुरुआत दोहराई। नए ने संवाद से शुरुआत की। दोबारा लोड करने पर होल्ड-आउट पर्प्लेक्सिटी क्रमशः 17.21 और 17.05 थी। चेकपॉइंट की तुलना करते समय इन्फ़रेंस सेटिंग एक जैसी रखें।

</details>

<a id="checkpointing-8k"></a>

**एक GPU पर 8K में BF16 प्रशिक्षण।** H100 80 GB पर VRAM बचाने के लिए चेकपॉइंट के इनपुट CPU पर ऑफ़लोड करें। H200 141 GB पर हर लेयर की चेकपॉइंटिंग की तुलना में हर 8 में से 3 लेयर चुनने पर थ्रूपुट **19.2%** बढ़ा। आवंटित मेमोरी का अधिकतम स्तर **53.29 GiB** बढ़ गया।

<details markdown="1">
<summary>8,192 टोकन के लिए चेकपॉइंटिंग की रणनीति चुनें</summary>

हमने हर अपडेट में [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) के 8,192 टोकन वाले एक अंश का इस्तेमाल करके सीधे Qwen4 प्रशिक्षण मॉडल का समय मापा। हमने BF16 LoRA (रैंक और अल्फ़ा दोनों 8), फ़्यूज़्ड AdamW, `kohaku-fa-auto` और Inductor के रीजनल कम्पाइलेशन का इस्तेमाल किया। 3 वॉर्मअप के बाद अलग-अलग अंशों पर लगातार 16 अपडेट मापे। तालिकाओं में प्रति अपडेट औसत समय, कुल इनपुट टोकन को कुल समय से भाग देकर निकाला गया थ्रूपुट और PyTorch का अधिकतम मेमोरी उपयोग दिया है। इसमें लोड करने, कम्पाइल करने, मूल्यांकन करने और सहेजने का समय शामिल नहीं है।

| GPU और चेकपॉइंटिंग | मिलीसेकंड/अपडेट | इनपुट टोकन/सेकंड | आवंटित (GiB) | आरक्षित (GiB) |
| --- | ---: | ---: | ---: | ---: |
| H100 · `unsloth`, हर लेयर | 1,321.4 | 6,199 | 70.72 | 71.90 |
| H200 · `torch`, हर लेयर | 1,012.8 | 8,088 | 79.43 | 79.77 |
| H200 · `torch`, हर 8 में से पहली 3 लेयर | 849.7 | 9,641 | 132.72 | 132.99 |

**एक H200** के लिए ये फ़ील्ड खंड 4 के कॉन्फ़िगरेशन में मिलाएँ। नई आउटपुट डायरेक्टरी और इतने लंबे उदाहरण इस्तेमाल करें कि पूरा कॉन्टेक्स्ट भर जाए।

```json
{
  "lora_rank": 8,
  "lora_alpha": 8,
  "tokenizer_max_length": 8192,
  "attention_mechanism": "kohaku-fa-auto",
  "ramtorch": true,
  "ramtorch_target_modules": "model.language_model.layers.*",
  "ramtorch_transformer_percent": 0,
  "musubi_blocks_to_swap": 0,
  "gradient_checkpointing": true,
  "gradient_checkpointing_backend": "torch",
  "gradient_checkpointing_interval": 3,
  "gradient_checkpointing_segment_stride": 8,
  "dynamo_backend": "inductor",
  "dynamo_use_regional_compilation": true,
  "dynamo_fullgraph": true,
  "dynamo_wrapper": "cpp"
}
```

**एक H100** के लिए `gradient_checkpointing_backend` को `unsloth` पर सेट करें और `gradient_checkpointing_interval` व `gradient_checkpointing_segment_stride` दोनों हटाएँ। इससे SimpleTuner की अपनी CPU ऑफ़लोड सुविधा चालू होती है। अगर H200 पर हर 8 में से 3 लेयर चुनने पर मेमोरी कम पड़ती है, तो यही दो फ़ील्ड हटाएँ और बैकएंड `torch` रखें।

**हर 8 में से 3 लेयर क्यों?** Qwen4 हर चौथी लेयर में इंडेक्स्ड अटेंशन इस्तेमाल करता है। लेयर 1–3, 9–11 और इसी क्रम में आगे चेकपॉइंट लगाने पर 40 में से 15 लेयर की गणना दोबारा होती है। इंडेक्स्ड अटेंशन वाली सभी लेयर की ऐक्टिवेशन सहेजी जाती हैं। अलग से लिए गए ट्रेस में फ़ॉरवर्ड के कर्नेल लॉन्च 4,558 ही रहे और बैकवर्ड के 7,572 से घटकर 4,507 हो गए।

**रीजनल कम्पाइलेशन से कितना फ़ायदा हुआ?** H200 पर एक अलग परीक्षण में हमने अडैप्टर के वेट स्थिर रखे और हर लेयर पर चेकपॉइंटिंग की। 8 अपडेट में लगने वाले समय की माध्यिका ईगर मोड में 1,863 मिलीसेकंड थी और रीजनल कम्पाइलेशन से घटकर 1,005 मिलीसेकंड रह गई। ईगर मोड में हर 8 में से 3 लेयर चुनने पर मेमोरी कम पड़ गई। [मूल SDPA के साथ आज़माई गई अन्य रणनीतियाँ](../experimental/SEGMENTED_CHECKPOINTING.hi.md#qwen4) भी देखें।

**किन टेंसर का ट्रांसफ़र होता है?** फ़्रीज़ की गई 38.15 GiB की n-gram तालिका CPU पर ही रहती है। 8K पर लेयर 2 फ़ॉरवर्ड पास में 32 MiB की पंक्तियाँ पढ़ती है और दोबारा गणना के समय फिर उतना ही डेटा पढ़ती है। डिकोडर के बाकी वेट GPU पर रहते हैं। H100 पर बड़े ट्रांसफ़र तब होते हैं जब बैकवर्ड पास के लिए लेयर के सहेजे गए इनपुट वापस GPU पर लाए जाते हैं। डिकोडर के कम्पाइल किए गए हिस्सों में Dynamo ने कोई ग्राफ़ ब्रेक दर्ज नहीं किया। इनमें CPU पर तालिका में खोज भी शामिल है।

हमने PyTorch 2.15.0+cu132, Transformers 5.27.1 और PEFT 0.22.0 के साथ `TORCH_BLAS_PREFER_CUBLASLT=1` और `PYTORCH_ALLOC_CONF=expandable_segments:True` सेट किए।

</details>

<details markdown="1">
<summary>प्रीफ़ेच, चुनिंदा गणनाएँ दोहराने या बीच की ऐक्टिवेशन को CPU पर भेजने के विकल्प आज़माएँ</summary>

**ट्रेनर की सेटिंग।** इन विकल्पों के लिए [Qwen4 की ऐक्टिवेशन से जुड़े बदलाव](https://github.com/bghira/SimpleTuner/pull/4035) ज़रूरी हैं। ऊपर दी गई अपनी GPU की कॉन्फ़िगरेशन से शुरू करें। बदलावों को मॉडल में शामिल करने के बाद हमने हर कॉन्फ़िगरेशन में फिर से 16 अपडेट का समय मापा। शुरुआत में ट्रेनर प्रीफ़ेच को आज़माता है। अगर फ़ॉरवर्ड और बैकवर्ड पास का कुल समय 2% से ज़्यादा घटता है, तो प्रीफ़ेच चालू रहता है।

- **H100।** `gradient_checkpointing_offload_prefetch` को `true` पर सेट करें। आवंटित मेमोरी 70.72 GiB रही और थ्रूपुट 6,126 से बढ़कर 7,179 इनपुट टोकन/सेकंड हो गया। अगर VRAM में जगह हो, तो `qwen4_keep_indexed_layers` को `4` पर सेट करके देखें। `5` पर हमें 7,285 टोकन/सेकंड मिले, लेकिन 77.27 GiB मेमोरी आरक्षित होने के कारण बहुत कम जगह बची।
- **H200 पर अधिकतम थ्रूपुट।** `gradient_checkpointing_interval` और `gradient_checkpointing_segment_stride` हटा दें। `gradient_checkpointing` को `false`, `qwen4_gdn_budget_layers` को `20` और `qwen4_gdn_memory_budget` को `0.60` पर सेट करें। हर 8 में से 3 लेयर की चेकपॉइंटिंग पर 9,666 टोकन/सेकंड मिले थे। नई सेटिंग में 133.11 GiB आवंटित मेमोरी के साथ 10,041 टोकन/सेकंड मिले।
- **H200 पर कम VRAM।** हर 8 में से 3 लेयर की चेकपॉइंटिंग जारी रखें। `qwen4_offload_intermediate_layers` को `36` और `gradient_checkpointing_offload_prefetch` को `true` पर सेट करें। सेगमेंट के बीच की कुछ ऐक्टिवेशन को CPU पर भेजने से आवंटित मेमोरी का अधिकतम स्तर 132.72 से घटकर 124.47 GiB हो गया और थ्रूपुट 9,538 टोकन/सेकंड रहा।

**शुरुआती प्रयोग।** नीचे की तालिका में हर मूल प्रोटोटाइप के 16 अपडेट के नतीजे हैं। अब ट्रेनर PyTorch को डेटा इस्तेमाल करने वाली CUDA स्ट्रीम पर मेमोरी दोबारा इस्तेमाल करने देता है। इससे डेटा वापस लाने वाले बफ़र का आकार बदला जा सकता है।

| GPU और प्रोटोटाइप | मिलीसेकंड/अपडेट | इनपुट टोकन/सेकंड | आवंटित (GiB) | आरक्षित (GiB) |
| --- | ---: | ---: | ---: | ---: |
| H100 · चेकपॉइंट के इनपुट पहले से मँगाना | 1,143.2 | 7,166 | 70.72 | 73.93 |
| H100 · प्रीफ़ेच और 4 लेयर की ऐक्टिवेशन सहेजना | 1,109.0 | 7,387 | 74.96 | 77.84 |
| H100 · इनपुट वापस लाने के लिए दो बफ़र और 5 लेयर की ऐक्टिवेशन सहेजना | 1,094.4 | 7,485 | 76.81 | 77.86 |
| H200 · 20 Gated DeltaNet लेयर के लिए मेमोरी बजट | 818.6 | 10,007 | 133.11 | 133.40 |

**H100।** हर चेकपॉइंट को एक स्थायी लेबल देने पर SimpleTuner ने सीख लिया कि अगला कौन सा इनपुट मँगाना है। एक अलग ट्रेस में 256 MiB के 38 ट्रांसफ़र (कुल 9.5 GiB) से इनपुट वापस GPU पर लाए गए। इन ट्रांसफ़र के दौरान GPU पर साथ-साथ गणना होने का समय 0% से बढ़कर **93.3%** हो गया। दोनों बार 12,132 कर्नेल लॉन्च हुए। सिर्फ़ प्रीफ़ेच से थ्रूपुट **15.6%** बढ़ गया और आवंटित मेमोरी का अधिकतम स्तर वही रहा।

हमने इंडेक्स्ड अटेंशन वाली लेयर 28, 32, 36 और 40 की ऐक्टिवेशन सहेजीं। दूसरे प्रोटोटाइप में लेयर 24 को भी शामिल किया और इनपुट वापस लाने के लिए बारी-बारी से दो GPU बफ़र इस्तेमाल किए। इस तरीके से H100 के शुरुआती परीक्षण के मुकाबले थ्रूपुट **20.7%** बढ़ा। एक अलग तुलना में बफ़र फिर से इस्तेमाल करने पर 8 अपडेट के दौरान मेमोरी आवंटन के लिए 16 की जगह 0 बार दोबारा कोशिश करनी पड़ी। छठी लेयर की ऐक्टिवेशन सहेजने पर मेमोरी कम पड़ गई।

**H200।** हमने पूरी लेयर की चेकपॉइंटिंग बंद कर दी और Inductor को तय करने दिया कि 20 Gated DeltaNet लेयर के अंदर किन बीच के टेंसर की गणना दोहरानी है। [हर क्षेत्र के लिए ऐक्टिवेशन मेमोरी का बजट](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/autograd/graph.py#L574-L644) `0.60` रखने से ऐसी हर लेयर में सहेजे गए बीच के टेंसर 3,105 MiB से घटकर 671 MiB रह गए। हर 8 में से 3 लेयर वाली रणनीति की तुलना में थ्रूपुट **3.8%** बढ़ा।

H200 पर एक और प्रोटोटाइप में हर 8 में से 3 लेयर वाली रणनीति बरकरार रखी और MoE व Gated DeltaNet की कुछ ऐक्टिवेशन CPU पर ऑफ़लोड कीं। उन्हीं 8 इनपुट पर आवंटित मेमोरी का अधिकतम स्तर **8.06 GiB** घटा और प्रति अपडेट समय की माध्यिका 841 से बढ़कर 849 मिलीसेकंड हो गई।

एक अलग जाँच में हमने अडैप्टर के वेट स्थिर रखे। सभी 8 इनपुट पर हर तरीके का लॉस उसी GPU पर हर लेयर की चेकपॉइंटिंग से मिले लॉस से मेल खाया। ग्रेडिएंट में थोड़ा अंतर फिर भी रहा। लंबा प्रशिक्षण शुरू करने से पहले अपने डेटा पर अलग रखे गए उदाहरणों के लॉस और जनरेट किए गए टेक्स्ट की तुलना करें।

</details>

**लंबे कॉन्टेक्स्ट के बेंचमार्क।** तालिकाओं में **सभी GPU पर कुल इनपुट टोकन/सेकंड** और **सबसे ज़्यादा मेमोरी इस्तेमाल करने वाले GPU का अधिकतम उपयोग (GiB)** दिया है। रैंक 8 के इन छोटे LoRA परीक्षणों में सिंथेटिक टेक्स्ट दोहराया गया था। इनसे शुरुआती सेटिंग चुनें, फिर अपने डेटा पर गति और अलग रखे गए उदाहरणों पर लॉस मापें। खंड 9 में रैंक 16 का अलग परीक्षण है।

<details markdown="1">
<summary>H200 पर 32K से 128K टोकन के अनुक्रम चलाएँ</summary>

चार H200 पर 32K के लिए इन फ़ील्ड को खंड 4 के कॉन्फ़िग में मिलाएँ। नई आउटपुट डायरेक्टरी और उतनी लंबाई के उदाहरणों वाला डेटासेट लें। `tokenizer_max_length` बढ़ाने से सिर्फ़ सीमा बढ़ती है। 64K या 128K के लिए `65536` या `131072` इस्तेमाल करें। वैलिडेशन एक GPU पर चलता है, इसलिए उसे अलग से जाँचें।

```json
{
  "lora_rank": 8,
  "lora_alpha": 8,
  "attention_mechanism": "diffusers",
  "gradient_checkpointing": true,
  "tokenizer_max_length": 32768,
  "num_processes": 4,
  "context_parallel_size": 4,
  "context_parallel_comm_strategy": "allgather",
  "musubi_blocks_to_swap": 1
}
```

दोनों कॉलम में eager निष्पादन, Gated DeltaNet का फ़्यूज़्ड स्कैन और एक ब्लॉक का स्वैप इस्तेमाल हुआ। n-gram तालिका होस्ट RAM में रहती है। आखिरी कॉलम संतुलन के बाद का अधिकतम उपयोग दिखाता है।

| कॉन्टेक्स्ट | GPU | मूल क्रम | संतुलित | बढ़त | GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32K | 1 | 1,915 | — | — | 127.48 |
| 32K | 2 | 3,014 | 3,638 | +20.7% | 98.73 |
| 32K | 4 | 5,283 | 6,608 | +25.1% | 84.05 |
| 64K | 4 | 3,415 | 4,881 | +42.9% | 100.01 |
| 128K | 4 | 1,990 | 3,072 | +54.4% | 131.89 |

32K पर चार GPU एक अनुक्रम को एक GPU की तुलना में **3.45 गुना** तेज़ी से संसाधित करते हैं। अटेंशन ड्रॉपआउट शून्य हो और हर CP शार्ड के दोनों हिस्से 512 टोकन के पूरे ब्लॉक में बँट सकें, तो SimpleTuner शुरुआती और अंतिम क्वेरी को अपने आप जोड़ियों में बाँटता है। सभी वेट GPU पर रखकर लिए गए अलग 32K ट्रेस में चारों रैंक का अटेंशन समय 0.55–3.20 सेकंड से घट-बढ़कर हर रैंक पर 1.87 सेकंड हुआ। रैंक 0 का NCCL समय 2.97 से घटकर 0.10 सेकंड हुआ।

</details>

<details markdown="1">
<summary>ज़्यादा उदाहरणों और लंबे कॉन्टेक्स्ट के बीच चुनाव करें</summary>

चार GPU पर हर रेप्लिका में एक उदाहरण और बिना ग्रेडिएंट संचय के, `context_parallel_size` को `1`, `2` या `4` रखने पर हर चरण में क्रमशः 4, 2 या 1 स्वतंत्र उदाहरण चलते हैं। अपडेट की तुलना करते समय कुल बैच आकार ध्यान में रखें।

| 4 × H200, 32K | उदाहरण/चरण | स्वैप ब्लॉक | टोकन/सेकंड | GiB |
| --- | ---: | ---: | ---: | ---: |
| DDP | 4 | 1 | 7,640 | 128.34 |
| CP4 | 1 | 1 | 6,608 | 84.05 |
| 2 × CP2 | 2 | 0 | 6,072 | 138.96 |
| परतों का क्रमिक विभाजन (प्रोटोटाइप) | 2 | 0 | 3,862 | 114.69 |

DDP ने चार गुना उदाहरण संसाधित करके एक GPU का 3.99 गुना थ्रूपुट दिया। आखिरी दो पंक्तियों में कुल बैच एक जैसा था, सभी वेट GPU पर थे और क्वेरी का मूल क्रम था। प्रोटोटाइप में हर जोड़ी के दोनों GPU पर 20-20 परतें थीं। एक चरण से दूसरे में 1 GiB ऐक्टिवेशन गए और ग्रेडिएंट वापस आए। एक समय में एक ही चरण चला। यह विकल्प ट्रेनर में उपलब्ध नहीं है।

</details>

<details markdown="1">
<summary>एक H100 80 GB पर ऑफ़लोड की रणनीति चुनें</summary>

8K BF16 के लिए पहले सिर्फ़ फ़्रीज़ की गई n-gram तालिका (38.15 GiB) CPU पर रखें। इन सेटिंग को खंड 4 में मिलाएँ। `unsloth` चेकपॉइंटिंग बैकएंड सहेजी गई ऐक्टिवेशन CPU पर भेजता है। प्रशिक्षण SimpleTuner में ही चलता है।

```json
{
  "lora_rank": 8,
  "lora_alpha": 8,
  "attention_mechanism": "diffusers",
  "gradient_checkpointing": true,
  "tokenizer_max_length": 8192,
  "gradient_checkpointing_backend": "unsloth",
  "musubi_blocks_to_swap": 0,
  "ramtorch": true,
  "ramtorch_target_modules": "model.language_model.layers.*",
  "ramtorch_transformer_percent": 0
}
```

सभी 602 समर्थित प्रोजेक्शन (3.32 GiB) ज़रूरत पर भेजने के लिए `ramtorch_transformer_percent` को `100` करें। पैक किए गए BF16 एक्सपर्ट GPU पर फिर भी लगभग 60 GiB लेते हैं। पूरे ब्लॉक भेजने के लिए `ramtorch` बंद करें और `musubi_blocks_to_swap` को `4` करें।

| कॉन्टेक्स्ट | वेट | ऑफ़लोड | चेकपॉइंटिंग | टोकन/सेकंड | GiB |
| --- | --- | --- | --- | ---: | ---: |
| 4K | BF16 | सिर्फ़ तालिका | torch | 1,231 | 74.76 |
| 4K | BF16 | Musubi × 4 | torch | 1,062 | 70.02 |
| 8K | BF16 | RamTorch 100% | torch | मेमोरी कम पड़ी | — |
| 8K | BF16 | Musubi × 4 | torch | 899 | 77.89 |
| 8K | BF16 | सिर्फ़ तालिका | unsloth | 941 | 74.54 |
| 8K | BF16 | RamTorch 100% | unsloth | 894 | 74.49 |
| 8K | BF16 | Musubi × 4 | unsloth | 876 | 68.85 |
| 12K | BF16 | RamTorch 100% | unsloth | 738 | 78.17 |
| 8K | INT8 | RamTorch 100% | torch | 815 | 53.90 |
| 8K | INT8 | Musubi × 4 | torch | 604 | 52.23 |

INT8 परीक्षणों में `base_model_precision` = `int8-torchao` और `quantize_via` = `pipeline` थे। दोनों ने अडैप्टर सहेजे। डीक्वांटाइज़ेशन के दौरान राउंडिंग के अंतर से अपडेट बदल सकते हैं। लंबे प्रशिक्षण से पहले अलग रखे डेटा पर लॉस जाँचें।

4K के आठ चरणों में डिकोडर का निष्पादन क्रम सीखने से बेकार प्रीफ़ेच 1.91 से 0.18 GiB और फ़ॉरवर्ड पास में ज़रूरत पर डेटा ट्रांसफ़र 7.52 से 3.69 GiB रह गया। कई GPU पर `/dev/shm` की खाली जगह जाँचें। ज़रूरत हो तो इसे बढ़ाएँ या हर प्रक्रिया के लिए CPU पर अलग कॉपी रखने के लिए `SIMPLETUNER_RAMTORCH_SHARED_PARAMETERS=0` सेट करें। दो H200 पर 8K RamTorch परीक्षण में वेट शेयरिंग बंद करने पर सिर्फ़ 64 MiB साझा मेमोरी वाले कंटेनर में CP2 की गति 1,398 टोकन/सेकंड और अधिकतम उपयोग 76.92 GiB रहा।

</details>

<details markdown="1">
<summary>रीजनल कम्पाइलेशन कब फ़ायदेमंद है</summary>

पहले चरण का समय अलग से मापें। अगर अनुक्रमों की लंबाई बार-बार एक जैसी रहती है, तो इन सेटिंग को अपने काम कर रहे eager कॉन्फ़िग में मिलाएँ। रैपर की तुलना के लिए `dynamo_wrapper` को `python` करें।

```json
{
  "dynamo_backend": "inductor",
  "dynamo_use_regional_compilation": true,
  "dynamo_fullgraph": true,
  "dynamo_wrapper": "cpp"
}
```

| 32K सेटअप | मोड | पहला चरण (सेकंड) | बाद के चरण (सेकंड) | टोकन/सेकंड | GiB |
| --- | --- | ---: | ---: | ---: | ---: |
| 2 × H100 | Eager | 42.84 | 18.98 | 1,727 | 40.2 |
| 2 × H100 | Python | 48.20 | 16.06 | 2,041 | 45.3 |
| 2 × H100 | C++ | 48.22 | 15.92 | 2,058 | 40.2 |
| 4 × H200 | Eager | 6.85 | 4.71 | 6,957 | 123.8 |
| 4 × H200 | C++ | 108.88 | 3.36 | 9,761 | 124.2 |

एक ही हार्डवेयर की पंक्तियाँ आपस में मिलाएँ। H100 पर पहले से भरा कैश, CP2, 39 स्वैप ब्लॉक और मूल क्वेरी क्रम था। H200 पर खाली कैश, CP4, संतुलित क्वेरी और सभी वेट GPU पर थे। H200 पर C++ ने बाद के हर चरण में लगभग 1.35 सेकंड बचाए। इस दर से पहले चरण के अतिरिक्त 102 सेकंड की भरपाई करीब 76 और चरणों में होगी।

कम्पाइलेशन तालिका में H200 वाले रन दोहराने के लिए `musubi_blocks_to_swap` को `0` रखें और `ramtorch` बंद रखें। ऊपर के 32K उदाहरण में एक ब्लॉक स्वैप करने से eager मोड में प्रति GPU लगभग 40 GiB बचते हैं।

दोनों रैपर में कोई ग्राफ़ ब्रेक दर्ज नहीं हुआ। H200 पर चार अपडेट के बाद eager और C++ की LoRA B मैट्रिक्स के बीच कोसाइन समानता 0.788 थी। सभी वेट के मान सीमित होने से एक जैसे अभिसरण की पुष्टि नहीं होती। समान टोकन पर प्रशिक्षण के बाद अलग रखे डेटा का लॉस और तैयार टेक्स्ट मिलाकर देखें।

</details>

<details markdown="1">
<summary>एक जैसी ऑफ़लोड सेटिंग पर H100 और H200 मिलाकर देखें</summary>

बेसलाइन में शुरुआती CP कार्यान्वयन, eager निष्पादन और 39 स्वैप ब्लॉक इस्तेमाल हुए। हर पंक्ति में सभी GPU मिलकर एक अनुक्रम संसाधित करते हैं। आँकड़ों में वेट ट्रांसफ़र का समय शामिल है। एक H100 पर 64K और दो पर 128K में मेमोरी कम पड़ी।

| कॉन्टेक्स्ट | GPU | H100 टोकन/सेकंड | H200 टोकन/सेकंड | H200 की बढ़त |
| --- | ---: | ---: | ---: | ---: |
| 32K | 1 | 370 | 466 | +26.2% |
| 32K | 2 | 568 | 710 | +24.8% |
| 32K | 4 | 835 | 1,000 | +19.8% |
| 64K | 4 | 589 | 751 | +27.5% |
| 128K | 4 | 375 | 482 | +28.4% |

दो H100 पर 64K में 376 टोकन/सेकंड मिले (प्रति GPU 71.88 GiB)। चार H100 पर 128K में प्रति GPU अधिकतम उपयोग 73.67 GiB था।

चार H100 पर 32K में स्वैप घटाकर 12 ब्लॉक करने से थ्रूपुट 835 से 918 टोकन/सेकंड और अधिकतम उपयोग 25.85 से 68.57 GiB हुआ। 39 स्वैप ब्लॉक, चेकपॉइंट अंतराल 7 और सेगमेंट स्ट्राइड 8 पर 42.47 GiB में 829 टोकन/सेकंड मिले। अंतराल 2 और स्ट्राइड 4 पर मेमोरी कम पड़ी। खाली VRAM को पहले ज़्यादा वेट GPU पर रखने में लगाएँ।

चार H200 पर 32K और 39 स्वैप ब्लॉक के साथ सिर्फ़ फ़्यूज़्ड स्कैन ने गति 1,000 से 2,887 टोकन/सेकंड की। सभी वेट GPU पर रखने से क्वेरी संतुलन से पहले ही 5,546 टोकन/सेकंड मिले। एक H200 पर 32K में भी ऑफ़लोड ज़रूरी था।

</details>

<details markdown="1">
<summary>Gated DeltaNet की आवर्ती अवस्था FP32 में क्यों रहती है</summary>

एक H100 पर 32K और 39 स्वैप ब्लॉक के साथ फ़्यूज़्ड स्कैन से प्रशिक्षण की गति 370 से 1,334 टोकन/सेकंड हुई। तालिका में आठ वैल्यू हेड वाले एक Gated DeltaNet ऑपरेशन के फ़ॉरवर्ड और बैकवर्ड का कुल समय है। eager का आउटपुट और सभी पाँच इनपुट ग्रेडिएंट Transformers से बिट दर बिट मिले।

| कॉन्टेक्स्ट | Transformers (ms) | फ़्यूज़्ड (ms) | गति में बढ़त |
| --- | ---: | ---: | ---: |
| 8K | 96.33 | 5.25 | 18.4× |
| 32K | 658.16 | 19.04 | 34.6× |
| 64K | 2,193.11 | 37.28 | 58.8× |
| 128K | 7,946.59 | 73.56 | 108.0× |

32K इनपुट पर फ़्यूज़्ड स्कैन से आवर्ती गणना के ग्राफ़ में नोड की संख्या 8,269 से घटकर 79 हुई। C++ रैपर के साथ Inductor में अकेले इस ऑपरेशन ने 128K पर 49.66 मिलीसेकंड लिए।

कर्नेल मैट्रिक्स गुणन में BF16 और अवस्था के लिए FP32 इस्तेमाल करता है। हमने 32K पर पहली परत की वास्तविक ऐक्टिवेशन और एक स्थिर अपस्ट्रीम ग्रेडिएंट से हर 64 टोकन पर अवस्था की राउंडिंग का अनुकरण किया। यहाँ FP32 के सापेक्ष L2 त्रुटियाँ हैं। अंतिम कॉलम पाँच इनपुट ग्रेडिएंट में सबसे बड़ी त्रुटि दिखाता है।

| अवस्था | आउटपुट त्रुटि | अधिकतम ग्रेडिएंट त्रुटि |
| --- | ---: | ---: |
| FP32 | 0% | 0% |
| BF16, निकटतम | 3.99% | 5.39% |
| BF16, स्टोकैस्टिक | 0.81% | 4.99% |
| BF16, Kahan क्षतिपूर्ति | 0.21% | 1.28% |
| INT8, प्रति कॉलम | 8.55% | 30.40% |

प्रशिक्षण में अवस्था हमेशा FP32 रहती है। सिर्फ़ वेट को INT8 में क्वांटाइज़ करने पर भी यह नहीं बदलती।

</details>

<details markdown="1">
<summary>मूल SDPA के साथ लंबे कॉन्टेक्स्ट के बेंचमार्क कैसे दोहराएँ</summary>

परीक्षणों में `Qwen/Qwen4-35B-A3B`, BF16 गणना, LoRA रैंक और अल्फ़ा 8, AdamW, PyTorch का मूल SDPA, हर रेप्लिका पर एक उदाहरण और एक संचय चरण था। जहाँ अलग से न लिखा हो, वहाँ पूरी ऐक्टिवेशन चेकपॉइंटिंग इस्तेमाल हुई। सटीक इनपुट लंबाई के लिए एक छोटा अंश दोहराया गया। 32K में प्रॉम्प्ट सहित 32,768 टोकन हैं।

**लंबे कॉन्टेक्स्ट के परीक्षणों का हार्डवेयर और सॉफ़्टवेयर** · H100 80 GB · H200 141 GB · PyTorch 2.15.0+cu132 · Transformers 5.27.1 · PEFT 0.22.0

लंबे कॉन्टेक्स्ट के उदाहरणों में एक समान माप के लिए `attention_mechanism` को `diffusers` रखकर मूल SDPA इस्तेमाल किया है। CP में `kohaku-fa-auto` भी मूल SDPA चुनता है। खंड 9 में प्रशिक्षकों की 8K तुलना के लिए CuTe का स्वचालित चयन इस्तेमाल हुआ।

पहला चरण छोड़कर मापे गए चरणों के कुल इनपुट टोकन को उनके कुल समय से भाग दें। सभी CP रैंक पर फैले एक अनुक्रम को सिर्फ़ एक बार गिनें। हमने अगले दो या तीन चरण मापे और हर एक या दो सेकंड पर मेमोरी उपयोग दर्ज किया। क्षणिक अधिकतम उपयोग इससे ज़्यादा हो सकता है। लोड करने, सहेजने और मूल्यांकन का समय शामिल नहीं है। असली उदाहरणों से दोबारा मापें क्योंकि टेक्स्ट से एक्सपर्ट का चयन बदलता है।

</details>

<a id="8-qwen4"></a>

## 9. Qwen4 प्रशिक्षण की तुलना

एक H100 80 GB, डिकोडर की सभी 40 लेयर, रैंक 16 की BF16 LoRA, बैच एक, 8,192 इनपुट टोकन, फ़्यूज़्ड AdamW और CPU पर स्थिर n-gram तालिका। दोनों में वही पहले से टोकन बनाए गए अनुक्रम थे। तालिका में दो वॉर्मअप के बाद सात चरणों की मध्यिका गति और वॉर्मअप सहित PyTorch की अधिकतम आवंटित मेमोरी है। (PyTorch 2.15.0+cu132, Transformers 5.27.1, PEFT 0.22.0, Unsloth Zoo 2026.12.9).

| ट्रेनर | Qwen4 कार्यप्रवाह | इनपुट टोकन/सेकंड | अधिकतम आवंटन |
| --- | --- | ---: | ---: |
| SimpleTuner | LoRA, LoKr, INT8, मूल्यांकन मेट्रिक और लाइव जवाब | 8,056 | 77.73 GiB |
| [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit) | अनुकूलित LoRA कर्नेल और प्रशिक्षण के लिए अलग 4-बिट चेकपॉइंट | 8,109 | 72.98 GiB |
| [TRL](https://huggingface.co/docs/trl/en/sft_trainer) | SFT और [Qwen4 async GRPO](https://huggingface.co/blog/qwen4) के लिए Python ट्रेनर | — | — |
| [Axolotl](https://docs.axolotl.ai/docs/models/qwen4.html) | टेक्स्ट और विज़न QLoRA के YAML उदाहरण | — | — |

SimpleTuner ने क्षेत्रीय कंपाइलेशन और स्वचालित CuTe चयन इस्तेमाल किया। Unsloth 2026.12.11 ने पुनर्गणना की। इस छोटे परीक्षण में Unsloth लगभग 0.7% तेज़ था और उसने 4.75 GiB कम मेमोरी ली। गति में लोडिंग, डेटा तैयारी, कंपाइलेशन वॉर्मअप, सहेजना और मूल्यांकन शामिल नहीं हैं। डैश का अर्थ है कि समान माप उपलब्ध नहीं है। इन आँकड़ों से अभिसरण या कुल समय का अनुमान नहीं लगाया जा सकता।

<a id="9"></a>

## 10. समस्या निवारण

| लक्षण | क्या जाँचें |
| --- | --- |
| रिकॉर्ड सीमा से लंबा है | बताई गई लाइन जाँचें। सीमा बढ़ाने से पहले टेक्स्ट छोटा करें या वीडियो फ़्रेम घटाएँ। |
| सुपरवाइज़्ड लक्ष्य नहीं हैं | जाँचें कि प्रॉम्प्ट के बाद असिस्टेंट का जवाब खाली न हो और संदेश सही क्रम में हों। |
| शुरू में मेमोरी कम है | पहले बेस वेट की जगह जाँचें। छोटा कॉन्टेक्स्ट लोडिंग के बाद ऐक्टिवेशन की मेमोरी बचाता है। |
| अडैप्टर लोड नहीं होता | दोनों PEFT फ़ाइलें, बेस रिविज़न और अडैप्टर का प्रकार जाँचें। LoKr का लोडर अलग है। |

[DATALOADER](../DATALOADER.hi.md) · [OPTIONS](../OPTIONS.hi.md) · [API](../api/TUTORIAL.hi.md)
