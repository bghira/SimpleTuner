# Qwen4 को दृश्य आगे बढ़ाना सिखाएँ

एक जुआरी को विरासत में वही दुकान मिले जहाँ उसने अपनी घड़ी गिरवी रखी थी, तो वह क्या करेगा? अंग्रेज़ी कथा साहित्य पर LoRA प्रशिक्षण से पहले और बाद में [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) को यही शुरुआत देंगे। एक ऐसी लेखिका के अंशों पर भी दोनों के पूर्वानुमान मापेंगे जिनकी रचनाएँ फ़ाइन-ट्यूनिंग से अलग रखी गई हैं।

**सुपरवाइज़्ड फ़ाइन-ट्यूनिंग** में जवाबों पर प्रशिक्षण होता है। **प्रीट्रेनिंग जारी रखने** के लिए कच्चा टेक्स्ट इस्तेमाल होता है। दोनों अगले टोकन का अनुमान लगाते हैं। SimpleTuner बेस मॉडल को स्थिर रखकर PEFT LoRA या LyCORIS LoKr अडैप्टर अपडेट करता है। यहाँ सभी वेट का प्रशिक्षण या शून्य से प्रीट्रेनिंग समर्थित नहीं है।

## 1. मेमोरी की योजना और इंस्टॉलेशन

[मॉडल](https://huggingface.co/blog/qwen4) में करीब 35 अरब मुख्य पैरामीटर और n-gram तालिका में 20.5 अरब पैरामीटर हैं। तय संस्करण के लिए लगभग 106 GiB डिस्क और कैश व चेकपॉइंट के लिए अतिरिक्त जगह रखें। इस उदाहरण में एक 80 GB H100 पर BF16 वेट, होस्ट RAM में फ़्रीज़ की गई तालिका और डिकोडर के एक ब्लॉक की स्वैपिंग इस्तेमाल होती है। लोड करने के लिए पर्याप्त RAM रखें। अन्य विकल्प अनुभाग 7 में हैं।

[डेटा तैयार करने वाली स्क्रिप्ट](https://github.com/bghira/SimpleTuner/pull/3989) वाला संस्करण इस्तेमाल करें। अगर समीक्षा चल रही है तो नीचे `cd SimpleTuner` के तुरंत बाद `git fetch origin pull/3989/head` और `git switch --detach FETCH_HEAD` चलाएँ। ये कमांड Linux और CUDA 13.2 संगत ड्राइवर के लिए हैं। दूसरे प्लेटफ़ॉर्म के लिए [इंस्टॉलेशन](../INSTALL.hi.md) देखें। बाकी कमांड रिपॉज़िटरी की मूल डायरेक्टरी से चलाएँ।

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
