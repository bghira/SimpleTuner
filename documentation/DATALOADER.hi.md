# Dataloader कॉन्फ़िगरेशन फ़ाइल

यह `multidatabackend.example.json` के रूप में dataloader कॉन्फ़िगरेशन फ़ाइल का सबसे बेसिक उदाहरण है।

```json
[
  {
    "id": "something-special-to-remember-by",
    "type": "local",
    "instance_data_dir": "/path/to/data/tree",
    "crop": true,
    "crop_style": "center",
    "crop_aspect": "square",
    "resolution": 1024,
    "minimum_image_size": 768,
    "maximum_image_size": 2048,
    "minimum_aspect_ratio": 0.50,
    "maximum_aspect_ratio": 3.00,
    "target_downsample_size": 1024,
    "resolution_type": "pixel_area",
    "prepend_instance_prompt": false,
    "instance_prompt": "something to label every image",
    "only_instance_prompt": false,
    "caption_strategy": "textfile",
    "cache_dir_vae": "/path/to/vaecache",
    "repeats": 0
  },
  {
    "id": "an example backend for text embeds.",
    "dataset_type": "text_embeds",
    "default": true,
    "type": "aws",
    "aws_bucket_name": "textembeds-something-yummy",
    "aws_region_name": null,
    "aws_endpoint_url": "https://foo.bar/",
    "aws_access_key_id": "wpz-764e9734523434",
    "aws_secret_access_key": "xyz-sdajkhfhakhfjd",
    "aws_data_prefix": "",
    "cache_dir": ""
  }
]
```

अगर उदाहरण में सिर्फ़ चर्चा वाली सेटिंग हैं, तो उनकी कुंजियाँ कॉन्फ़िगरेशन ऐरे के संबंधित डेटासेट ऑब्जेक्ट में जोड़ें।

Datasets जोड़ने, संपादित करने या हटाने के लिए `simpletuner config [CONFIG_FILE]` में **Dataset Plan** का उपयोग करें। Plan सहेजने के बाद उसका `data_backend_config` संदर्भ मॉडल configuration में लिखने के लिए **Review & Save** का उपयोग करें। Plan के relative paths को working directory से पढ़ा जाता है।

## Configuration Options

### `id`

- **Description:** डेटासेट का unique identifier। एक बार सेट होने के बाद इसे स्थिर रहना चाहिए, क्योंकि यह डेटासेट को उसके state tracking entries से जोड़ता है।

### `disabled`

- **Values:** `true` | `false`
- **Description:** `true` होने पर यह डेटासेट प्रशिक्षण के दौरान पूरी तरह skip किया जाता है। बिना कॉन्फ़िगरेशन हटाए अस्थायी रूप से किसी डेटासेट को बाहर रखने के लिए उपयोगी।
- **Note:** `disable` स्पेलिंग भी स्वीकार करता है।

### `dataset_type`

- **Values:** `image` | `video` | `audio` | `caption` | `text` | `decision` | `text_embeds` | `image_embeds` | `conditioning_image_embeds` | `conditioning`
- **Description:** `image`, `video`, और `audio` datasets मुख्य training samples रखते हैं। `text_embeds` में text encoder cache के outputs होते हैं, `image_embeds` में VAE latents (जब मॉडल VAE उपयोग करता है) होते हैं, और `conditioning_image_embeds` cached conditioning image embeddings (जैसे Wan 2.2 I2V के लिए CLIP vision features) स्टोर करते हैं। जब किसी dataset को `conditioning` के रूप में चिन्हित किया जाता है, तो उसे [conditioning_data option](#conditioning_data) के जरिए `image` dataset से जोड़ा जा सकता है।
- **Note:** Text और image embed datasets की परिभाषा image datasets से अलग होती है। Text embed dataset केवल text embed objects स्टोर करता है। Image dataset training data स्टोर करता है।
- **Note:** images और video को **एक ही** dataset में न मिलाएं। इन्हें अलग करें।

### `text`

Dataset में **Add text dataset** चुनें, स्थानीय फ़ोल्डर चुनें और **Preview first record** दबाएँ। फ़ोल्डर और उपफ़ोल्डर की .jsonl फ़ाइलों की हर पंक्ति एक उदाहरण है। क्रम बनाए रखने के लिए `shuffle` को `false` करें। प्रशिक्षण फिर शुरू करते समय फ़ाइलें और सैंपलिंग सेटिंग वही रखें।

```json
[
  {"id":"chat","type":"local","dataset_type":"text","instance_data_dir":"data/chat","train_batch_size":1,"shuffle":true},
  {"id":"dev","type":"local","dataset_type":"text","instance_data_dir":"data/dev","train_batch_size":1,"shuffle":false}
]
```

प्रशिक्षण और मूल्यांकन के लिए अलग फ़ोल्डर या अलग `record_file` चुनें। **Validation → Held-out text datasets** में मूल्यांकन के ID चुनकर स्टेप या एपॉक का अंतराल तय करें। नीचे दिया गया प्रशिक्षण कॉन्फ़िगरेशन हर 100 स्टेप पर `dev` के अधिकतम 64 रिकॉर्ड जाँचता है।

```json
{"eval_dataset_id":"dev","evaluation_type":"text","eval_steps_interval":100,"num_eval_images":64}
```

एक फ़ाइल पढ़ने के लिए `record_file` (Record file) में `train.parquet` जैसा सापेक्ष पथ दें। JSONL, JSON ऐरे, हेडर और टेक्स्ट कॉलम वाला CSV और Parquet समर्थित हैं। तालिकाओं के लिए रैंडम एक्सेस में अस्थायी डिस्क स्थान लगता है। Alpaca (`instruction`, वैकल्पिक `input`, `output`), ShareGPT (`conversations` में `from` और `value`) और `messages` की पहचान अपने आप होती है। जब `prompt` और `completion` संदेश सूचियाँ हैं, तो केवल `completion` में सहायक के उत्तरों पर प्रशिक्षण होता है।

सादे पाठ में सभी अगले टोकन पर प्रशिक्षण होता है। जोड़ों और बातचीत में केवल सहायक के उत्तरों पर लॉस की गणना होती है। वैकल्पिक सिस्टम संदेश के बाद उपयोगकर्ता और सहायक के संदेश बारी-बारी से रखें। सहायक के उत्तर में `reasoning_content` दे सकते हैं। वीडियो के लिए `fps` या `num_frames` चुनें। `--tokenizer_max_length` (मीडिया सहित डिफ़ॉल्ट 16,384) से बड़े रिकॉर्ड अस्वीकार होते हैं।

उपयोगकर्ता के किसी भी संदेश में `text`, `image` और `video` ब्लॉक रख सकते हैं। स्थानीय पथ डेटासेट फ़ोल्डर के सापेक्ष दें। मिलते हुए प्लेसहोल्डर न होने पर शीर्ष स्तर के `images` और `videos` पहले उपयोगकर्ता संदेश में जुड़ते हैं। `tools`, सहायक के `tool_calls` और समान आईडी वाले `tool` उत्तर समर्थित हैं। प्रशिक्षण में कॉल और सहायक के उत्तर शामिल हैं। टूल के नतीजे संदर्भ देते हैं।

```jsonl
{"text":"A robin is a bird."}
{"prompt":"What is on the table?","completion":"A pear.","images":["photo.jpg"]}
{"messages":[{"role":"user","content":"What moves?"},{"role":"assistant","content":"A train."}],"videos":["clip.mp4"],"media_kwargs":{"num_frames":8}}
{"instruction":"Summarize","input":"A train stops.","output":"The train halted."}
{"conversations":[{"from":"human","value":"Name a color."},{"from":"gpt","value":"Blue."}]}
{"messages":[{"role":"user","content":[{"type":"image","image":"photo.jpg"},{"type":"text","text":"What fruit?"}]},{"role":"assistant","content":"A pear."}]}
```

Hub से एक स्प्लिट आयात करें और प्रशिक्षण से पहले टोकन गिनें। हर `--column TARGET=SOURCE` एक कॉलम चुनता है। सभी कॉलम रखने के लिए मैपिंग छोड़ दें। `--subset`, `--split`, `--revision` या `--limit` से आयात सीमित करें। जाँच मॉडल के भार लोड किए बिना विश्वसनीय Qwen4 प्रोसेसर का कोड चलाती है और सीमा से लंबा रिकॉर्ड मिलने पर शून्य से अलग स्थिति कोड देती है। एक फ़ाइल के लिए `--record-file` दें।

```bash
simpletuner text import tatsu-lab/alpaca data/chat/train.jsonl --column instruction=instruction --column input=input --column output=output --limit 100
simpletuner text inspect data/chat --trust-remote-code --context-length 16384
```

### `decision`

डेटासेट पेज पर **Add decision dataset** चुनें। स्थानीय फ़ोल्डर चुनकर **Preview first record** से प्रश्नों की आईडी और लेबल जाँचें। SimpleTuner उपफ़ोल्डरों सहित सभी `.jsonl` फ़ाइलें पढ़ता है। सिर्फ़ एक फ़ाइल पढ़ने के लिए `record_file` में JSONL फ़ाइल, JSON ऐरे या नेस्ट किए गए प्रश्नों वाली Parquet फ़ाइल का सापेक्ष पथ दें। अलग मीडिया डेटासेट बंद रखें। एम्बेडिंग कैश की ज़रूरत नहीं है।

```json
[
  {
    "id": "tickets",
    "type": "local",
    "dataset_type": "decision",
    "instance_data_dir": "data/tickets",
    "train_batch_size": 1,
    "shuffle": true
  }
]
```

हर पंक्ति में टेक्स्ट या JSON के रूप में एक स्थिति दें। प्रश्न में `instructions` जोड़ सकते हैं। हर पंक्ति में कम से कम एक लेबल दें। `choice` के लिए विकल्प की कुंजी, `noul` के लिए बूलियन और `score` के लिए शून्य से शुरू होने वाला पूर्णांक इंडेक्स दें। बिना लेबल वाले प्रश्न भी इनपुट में रहते हैं। पहले हर रिकॉर्ड में लेबल वाले प्रश्नों की औसत हानि और फिर सभी रिकॉर्ड की औसत हानि निकाली जाती है।

```jsonl
{"state":{"error":"GPU out of memory"},"questions":{"route":{"type":"choice","criteria":{"compute":"GPU issue","storage":"Disk issue"}},"urgent":{"type":"noul","instructions":"Is the job blocked?"}},"targets":{"route":"compute","urgent":true}}
{"state":"Feature request","questions":{"priority":{"type":"score","criteria":["Low","Medium","High"]}},"targets":{"priority":0}}
```

`shuffle` का डिफ़ॉल्ट मान `true` है। क्रम बनाए रखने के लिए `false` चुनें। मॉडल `--tokenizer_max_length` (डिफ़ॉल्ट 16,384) के अनुसार स्थिति को छोटा करता है। यदि स्कीमा ही सीमा से बड़ा है तो त्रुटि आती है। प्रशिक्षण फिर शुरू करते समय फ़ाइलें और सैंपलिंग सेटिंग न बदलें।

`eval_dataset_id` से एक अलग निर्णय डेटासेट आरक्षित करें। केवल लेबल वाले प्रश्नों से हानि और सटीकता की गणना होती है। मूल्यांकन बंद होने पर भी ये रिकॉर्ड प्रशिक्षण में शामिल नहीं होते। [Clef-2](quickstart/CLEF2.hi.md)

`images` और `videos` में `instance_data_dir` से सापेक्ष स्थानीय पथों की सूची दें। यह नियम उपफ़ोल्डर की JSONL फ़ाइलों पर भी लागू होता है। फ़ोल्डर के अंदर दिखने वाली फ़ाइलें चुनें। URL, सिंबॉलिक लिंक और पैरेंट पथ स्वीकार नहीं होते। पूर्वावलोकन पथ जाँचकर संख्या दिखाता है। एक बैच में चित्र या वीडियो वाले रिकॉर्ड और केवल टेक्स्ट वाले रिकॉर्ड रख सकते हैं। वर्कर को JSONL और उनमें संदर्भित मीडिया की प्रतियाँ मिलती हैं।

```jsonl
{"state":"Inspect the delivery","images":["photos/box.jpg"],"videos":["clips/drop.mp4"],"media_kwargs":{"fps":2},"questions":{"damaged":{"type":"noul"}},"targets":{"damaged":true}}
```

वीडियो सैंपलिंग के लिए `media_kwargs.fps` या `media_kwargs.num_frames` चुनें। सभी फ़्रेम के लिए `do_sample_frames` को `false` करें। `media_kwargs` के अंदर `images_kwargs` और `videos_kwargs` में `size` और `do_resize` का उपयोग कर सकते हैं। वीडियो के लिए TorchCodec और संगत FFmpeg लाइब्रेरी चाहिए। मीडिया और प्रश्नों का कुल आकार `--tokenizer_max_length` में समाना चाहिए। प्रशिक्षण फिर शुरू करते समय संदर्भित फ़ाइलें न बदलें।

### `caption_file_extensions`

कैप्शन खोजने के लिए फ़ाइल एक्सटेंशन की यह वैकल्पिक गैर-खाली सूची दे सकते हैं, जैसे `["jsonl"]`। डिफ़ॉल्ट `["txt", "json", "jsonl"]` है। बैकएंड की अपनी मेटाडेटा और बकेट-कैश JSON फ़ाइलें हमेशा बाहर रखी जाती हैं, सहेजी गई फ़ाइल सूची से पुनः शुरू करने पर भी।

### `data_generator`

केवल `dataset_type: "caption"` (एकवचन) के लिए मान्य है। यह वैकल्पिक ऑब्जेक्ट चित्र, टेक्स्ट एम्बेडिंग और VAE कैशिंग से पहले हर कैप्शन के लिए सूची के **हर** रिज़ॉल्यूशन पर एक PNG और उसका टेक्स्ट बनाता है। परिणाम सामान्य चित्र प्रशिक्षण में जाते हैं; डिस्टिलर आवश्यक नहीं है। इस ऑब्जेक्ट के बिना कैप्शन डेटासेट को अब भी कैप्शन स्वीकार करने वाला डिस्टिलर चाहिए।

- `resolutions` (आवश्यक): `WIDTHxHEIGHT` स्ट्रिंग की गैर-खाली सूची; चौड़ाई और ऊँचाई 32 के गुणज हों। हर रिज़ॉल्यूशन `<id>-generated-<resolution>` बनाता है, मूल छोटी भुजा के पिक्सेल आकार पर प्रशिक्षण करता है और क्रॉप बंद रखता है। मूल डेटासेट की `probability` बकेटों में बराबर बाँटी जाती है।
- `batch_size` (डिफ़ॉल्ट `1`): जनरेशन बैच, प्रशिक्षण बैच से अलग। एक्सेलेरेटर की मेमोरी समाप्त होने पर उस रिज़ॉल्यूशन के असफल बैच को आधा करके उन्हीं सैंपलों और उन्हीं सीडों से दोबारा प्रयास होता है। सफल सीमाएँ जनरेशन मैनिफ़ेस्ट में सहेजी जाती हैं। बैच एक पर मेमोरी त्रुटि या कोई दूसरी त्रुटि जनरेशन रोक देती है।
- `num_inference_steps` (डिफ़ॉल्ट `40`), `guidance_scale` (`1.0`) और `seed` (`0`): इन्फ़रेंस सेटिंग। Qwen Image में गाइडेंस `true_cfg_scale` को जाती है; एक से अधिक मान खाली नेगेटिव प्रॉम्प्ट इस्तेमाल करते हैं। वैलिडेशन गाइडेंस इसे नहीं बदलती।
- `output_dir` (वैकल्पिक): डिफ़ॉल्ट `cache_dir/generated-captions/<id>`। आउटपुट रेसिपी के फ़िंगरप्रिंट में सहेजे जाते हैं और पुनः शुरू करने पर इस्तेमाल होते हैं। इसमें कैप्शन, इन्फ़रेंस सेटिंग, हल किए गए Hub रिविज़न और स्थानीय वज़न फ़ाइलों के आकार/संशोधन समय शामिल हैं। जनरेशन के दौरान मॉडल फ़ाइलें न बदलें। कैप्शन, मॉडल या इन्फ़रेंस बदलने पर अलग कैश बनता है; बैच बदलने पर नहीं।

जनरेशन बेस मॉडल पर अडैप्टर बंद करके होती है और केवल प्रीप्रोसेसिंग के लिए लोड किया गया ट्रांसफ़ॉर्मर मुक्त किया जाता है। मूल कैप्शन नहीं बदलते। जनरेशन के लिए एकल-प्रोसेस तैयारी रन आवश्यक है; कई प्रोसेस वाले `data_generator` रन कैप्शन पढ़ने से पहले अस्वीकृत होते हैं। वितरित प्रशिक्षण के लिए जनरेटेड डायरेक्टरी को सामान्य `image` डेटासेट बनाएं: हर रिज़ॉल्यूशन के लिए एक डेटासेट, `caption_strategy: "textfile"`, `crop: false`, `resolution_type: "pixel"` और `resolution` में उस बकेट की छोटी भुजा का आकार रखें। कैप्शन डेटासेट `dataloader_prefetch: true` का समर्थन करते हैं जब सभी प्रशिक्षण डेटासेट चेकपॉइंट में उपयोग किए गए बैचों की स्थिति सहेजते हैं। इसमें कैप्शन डेटासेट, Webshart का नेटिव शेड्यूल और उपयोग किए गए बैचों की स्थिति सहेजने वाले पारंपरिक इमेज, वीडियो और ऑडियो सैम्पलर शामिल हैं। कैप्शन सूची, रिज़ॉल्यूशन या डेटासेट टोपोलॉजी बदलने पर नया प्रशिक्षण शुरू करें; जनरेशन कैश का पुनः उपयोग ऐसे चेकपॉइंट रिज़्यूम को संगत नहीं बनाता।

स्थानीय कैप्शन खोज में जनरेटेड आउटपुट डायरेक्टरी स्रोत `instance_data_dir` के बाहर होनी चाहिए; ओवरलैप करने वाली डायरेक्टरी स्कैन से पहले अस्वीकृत होती हैं।

```json
{
  "id": "assistant-images",
  "type": "local",
  "dataset_type": "caption",
  "instance_data_dir": "data/prompts",
  "caption_strategy": "textfile",
  "data_generator": {
    "batch_size": 2,
    "resolutions": ["512x512", "768x1024"],
    "num_inference_steps": 40,
    "guidance_scale": 1.0,
    "seed": 42
  }
}
```

### `default`

- **केवल `dataset_type=text_embeds` पर लागू**
- `true` होने पर यह text embed dataset वह स्थान होगा जहाँ SimpleTuner validation prompt embeds जैसे text embed cache स्टोर करेगा। क्योंकि ये image data से pair नहीं होते, इनके लिए एक विशिष्ट लोकेशन चाहिए।

### `cache_dir`

- **केवल `dataset_type=text_embeds` और `dataset_type=image_embeds` पर लागू**
- **Description:** इस dataset के लिए embed cache files कहाँ स्टोर होंगी। `text_embeds` के लिए यही text encoder outputs लिखने की जगह है। `image_embeds` के लिए यही VAE latents स्टोर करने की जगह है।
- **Note:** यह `cache_dir_vae` से अलग है, जो primary image/video datasets पर VAE cache की जगह बताने के लिए सेट होता है।

### `train_batch_size`

इमेज और वीडियो डेटासेट में एक धनात्मक पूर्णांक देने पर वही बैच आकार सभी रिज़ॉल्यूशन पर लागू होता है। ज़्यादा रिज़ॉल्यूशन पर छोटा बैच इस्तेमाल करने के लिए `"resolution": [512, 1024]` के साथ `"train_batch_size": [8, 2]` दें। इससे 512 पर 8 और 1024 पर 2 सैंपल प्रति बैच मिलते हैं। दोनों सूचियों की लंबाई और क्रम समान होने चाहिए। दोहराए गए रिज़ॉल्यूशन भी गिनें और उनके लिए वही बैच आकार दें। WebUI में **Sampling → Batch Size** के तहत `8, 2` दर्ज करें।

- **Training behavior:** Independently sampled primary datasets (`image`, `video`, `audio`, `caption`, `text`, `decision`) resolved value को training microbatch size के रूप में उपयोग करते हैं। `conditioning` paired auxiliary data है; उसका resolved value metadata buckets का आकार तय कर सकता है, लेकिन अलग training microbatch नहीं बनाता और optimizer update की sample count में अलग से नहीं जुड़ता।
- **Description:** इस dataset के लिए global `--train_batch_size` को override करता है। Primary datasets के लिए resolved value sampler microbatch size, bucket sizing, और selected होने पर instantaneous sample count नियंत्रित करता है। `conditioning` के लिए यह केवल metadata और bucket preparation को प्रभावित करता है। Global value उपयोग करने के लिए unset छोड़ें।
- **Gradient accumulation:** एक accumulation window अलग resolved microbatch sizes वाले datasets चुन सकती है। एक optimizer update का global sample total सभी accumulation microsteps और data-parallel ranks के actual local microbatch sizes का योग है; बिना override वाला selected dataset उस rank पर global default उपयोग करता है।
- **Global reference:** Trainer-level learning-rate scaling और अन्य static configuration या reporting, जहाँ एक fixed batch size चाहिए, global `--train_batch_size` का ही उपयोग करते हैं। इसलिए mixed dataset overrides के साथ सामान्य global/effective batch-size formula configured reference है, हर optimizer update का exact sample count नहीं।
- **Gradient checkpointing:** Gradient checkpointing batch-size arithmetic को नहीं बदलता।
- **Default:** trainer के `--train_batch_size` argument पर fallback करता है।

### `write_batch_size`

- **केवल `dataset_type=text_embeds` पर लागू**
- **Description:** एक batch operation में कितने text embeds लिखे जाएँ। उच्च मान write throughput बढ़ा सकते हैं लेकिन अधिक memory लेते हैं।
- **Default:** trainer के `--write_batch_size` argument (आमतौर पर 128) पर fallback करता है।

### `text_encoder_batch_size`

- **केवल `dataset_type=text_embeds` पर लागू**
- **Description:** uncached text embeddings precompute करते समय एक text encoder forward में कितने captions encode किए जाएँ। उच्च मान throughput बढ़ा सकते हैं लेकिन अधिक VRAM लेते हैं।
- **Default:** trainer के `--text_encoder_batch_size` argument (default 1) पर fallback करता है।

### `text_cache_ondemand`

- **केवल `dataset_type=text_embeds` पर लागू**
- **Values:** `true` | `false`
- **Description:** सभी text embeddings की pre-computation छोड़ देता है। मौजूदा entries इस cache से पढ़ी जाती हैं; missing embeddings training या validation के दौरान encode होकर cache में लिखी जाती हैं।
- **Note:** इस `text_embeds` backend को assign किए गए सभी image या video datasets यही behavior अपनाते हैं। चुने हुए source datasets के लिए अलग behavior चाहिए तो दूसरा `text_embeds` backend बनाएँ और source dataset के `text_embeds` field से उसे assign करें।

### `text_cache_encode_only`

हर प्रशिक्षण बैच के लिए ऑनलाइन टेक्स्ट एन्कोडिंग चालू करने के लिए `text_embeds` बैकएंड पर यह विकल्प सेट करें। एन्कोडर मौजूदा एम्बेडिंग सहित एम्बेडिंग फ़ाइलों को पढ़ना और लिखना छोड़ देता है। डिफ़ॉल्ट मान `false` है। पहले से एम्बेडिंग तैयार करने के लिए अलग, लिखने योग्य Local या AWS बैकएंड का उपयोग करें।

### `text_cache_use_listing`

AWS `text_embeds` बैकएंड पर ऑफ़लाइन तैयारी से पहले कैश प्रीफ़िक्स के मौजूदा ऑब्जेक्ट का इंडेक्स बनाने के लिए `text_cache_use_listing` को `true` करें। यह पहले से काफ़ी भरे हुए कैश के लिए उपयोगी है। लिस्टिंग रन की आउटपुट डायरेक्टरी में एक अस्थायी SQLite फ़ाइल में स्ट्रीम होती है। एक आउटपुट डायरेक्टरी साझा करने वाले वर्कर उसी स्टोर के लिए एक इंडेक्स इस्तेमाल करते हैं। लिस्टिंग में न मिली कुंजियों की सीधे ऑब्जेक्ट से जाँच होती है। तैयारी पूरी होने तक उस प्रीफ़िक्स के मौजूदा ऑब्जेक्ट बनाए रखें। डिफ़ॉल्ट मान `false` है।

### `text_cache_disable`

- **केवल `dataset_type=text_embeds` पर लागू**
- **Values:** `true` | `false`
- **Description:** मौजूदा text embeddings पढ़ता है, लेकिन नए encoded embeddings नहीं लिखता। Missing entries training या validation के दौरान encode होती हैं, इसलिए यह option `text_cache_ondemand` को implicitly enable करता है।
- **Note:** global `--text_cache_disable` सभी text caches पर लागू होता है। जब global option false हो और केवल चुने हुए `text_embeds` backends के writes रोकने हों, तब यह backend option उपयोग करें।

### `text_embeds`

स्रोत डेटासेट में उसके `text_embeds` स्टोर का `id` दें। फ़ील्ड छोड़ने पर डिफ़ॉल्ट स्टोर चुना जाता है। अगर मॉडल टेक्स्ट एन्कोड करता है तो इमेज, वीडियो, ऑडियो, कैप्शन और कंडीशनिंग डेटासेट अपना स्टोर चुन सकते हैं।

### `image_embeds`

- **केवल `dataset_type=image` पर लागू**
- यदि unset हो, तो VAE outputs image backend पर स्टोर होंगे। अन्यथा, आप इसे किसी `image_embeds` dataset के `id` पर सेट कर सकते हैं और VAE outputs वहाँ स्टोर होंगे। Image data के साथ image_embed dataset को जोड़ने देता है।

### `conditioning_image_embeds`

- **`dataset_type=image` और `dataset_type=video` पर लागू**
- जब कोई मॉडल `requires_conditioning_image_embeds` रिपोर्ट करता है, तो cached conditioning image embeddings (उदाहरण: Wan 2.2 I2V के लिए CLIP vision features) स्टोर करने हेतु इसे किसी `conditioning_image_embeds` dataset के `id` पर सेट करें। यदि unset हो, तो SimpleTuner डिफ़ॉल्ट रूप से cache को `cache/conditioning_image_embeds/<dataset_id>` में लिखता है, जिससे यह VAE cache से टकराता नहीं है।
- जिन मॉडलों को इन embeds की आवश्यकता होती है, उन्हें अपनी primary pipeline के माध्यम से image encoder expose करना चाहिए। यदि मॉडल encoder प्रदान नहीं कर सकता, तो preprocessing जल्दी fail होगा, empty files silently generate करने की जगह।

#### `cache_dir_conditioning_image_embeds`

- **conditioning image embed cache destination के लिए वैकल्पिक override.**
- जब आप cache को किसी विशेष filesystem स्थान पर pin करना चाहते हैं या dedicated remote backend (`dataset_type=conditioning_image_embeds`) रखना चाहते हैं, तब इसे सेट करें। न सेट करने पर ऊपर बताया गया cache path स्वतः उपयोग होता है।

#### `conditioning_image_embed_batch_size`

- **conditioning image embeds बनाते समय batch size के लिए वैकल्पिक override.**
- यदि स्पष्ट रूप से न दिया जाए, तो `conditioning_image_embed_batch_size` trainer argument या VAE batch size डिफ़ॉल्ट होगा।

### Audio dataset configuration (`dataset_type=audio`)

Audio backends एक dedicated `audio` block सपोर्ट करते हैं ताकि metadata और bucket गणना duration‑aware रहे। उदाहरण:

```json
{
  "audio": {
    "max_duration_seconds": 90,
    "channels": 2,
    "bucket_strategy": "duration",
    "duration_interval": 15,
    "truncation_mode": "beginning"
  }
}
```

जब सभी enabled media datasets `dataset_type: "audio"` इस्तेमाल करते हैं, तब `SUPPORTS_FAKE_VIDEO_STREAM` वाली video
model families अपने आप audio-only training चुनती हैं। LTX-2 अपना native audio-only branch इस्तेमाल करता है।
MiniMax-H3 हर latent frame के लिए एक fake spatial video token रखता है और video loss को mask करता है। Standard LoRA
अपने आप `AUDIO_LORA_TARGET` चुनता है; explicit `peft_lora_target_modules` को प्राथमिकता मिलती है।

- **`bucket_strategy`** – फिलहाल `duration` डिफ़ॉल्ट है और clips को समान अंतराल वाले buckets में truncate करता है ताकि per‑GPU sampling batch गणना का सम्मान करे।
- **`duration_interval`** – seconds में bucket rounding (unset होने पर डिफ़ॉल्ट **3**)। `15` के साथ, 77s clip 75s bucket में जाएगा। यह single long clips को अन्य ranks को starve करने से रोकता है और truncation को समान interval पर मजबूर करता है।
- **`max_duration_seconds`** – इससे लंबे clips metadata discovery के दौरान पूरी तरह skip किए जाते हैं ताकि अत्यधिक लंबे tracks अनपेक्षित रूप से buckets न भरें।
- **`truncation_mode`** – bucket interval पर snap करते समय clip का कौन‑सा हिस्सा रखा जाए। विकल्प: `beginning`, `end`, या `random` (डिफ़ॉल्ट: `beginning`)।
- **`audio_only`** – audio-only mode का compatibility override; केवल-audio config इसे LTX-2 और MiniMax-H3 के लिए अपने आप enable करता है।
- **`target_resolution`** – legacy override; automatic fake stream model की minimal token geometry इस्तेमाल करता है।
- standard audio settings (channel count, cache directory) सीधे `simpletuner.helpers.data_backend.factory` द्वारा बनाए गए runtime audio backend पर मैप होते हैं। Padding जानबूझकर नहीं किया जाता—clips truncate होते हैं ताकि behavior ACE-Step जैसे diffusion trainers के साथ consistent रहे।

#### S2V training के लिए Audio configuration

`audio` block को **video** datasets पर रखा जा सकता है ताकि video files से audio स्वचालित रूप से extract हो। S2V (Sound-to-Video) training की आवश्यकता वाले models (जैसे Wan S2V) के लिए, यह block auto-inject होता है। ऐसे models जो audio support करते हैं लेकिन अनिवार्य नहीं करते (जैसे LTX-2), उनके लिए आपको `audio` section स्पष्ट रूप से जोड़ना होगा — इसके बिना, केवल video train होता है और audio loss स्वचालित रूप से mask हो जाता है।

```json
{
  "id": "my-videos",
  "type": "local",
  "dataset_type": "video",
  "instance_data_dir": "datasets/videos",
  "cache_dir_vae": "cache/vae/videos",
  "audio": {
    "auto_split": true,
    "sample_rate": 16000,
    "channels": 1,
    "allow_zero_audio": false
  }
}
```

यह स्वचालित रूप से एक `my-videos_audio` dataset बनाता है और इसे `s2v_datasets` के माध्यम से link करता है।

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `audio.auto_split` | bool | true | Video files से audio dataset auto-generate करें। `audio` section मौजूद होने पर default true। S2V-required models के लिए `audio` section न होने पर भी default true। |
| `audio.source_from_video` | bool | false | (Auto-set) दर्शाता है कि audio video से extract किया गया है |
| `audio.sidecar_match` | `stem` / `relative_path` | `stem` | अलग ऑडियो फ़ाइलों का मिलान ऑडियो रूट में वीडियो के फ़ाइल नाम से या वीडियो रूट के सापेक्ष पथ से करें। |
| `audio.allow_zero_audio` | bool | false | बिना audio stream वाले videos के लिए zero-filled audio generate करें |
| `audio.audio_only` | bool | false | Compatibility override; केवल-audio dataset config इसे LTX-2 और MiniMax-H3 के लिए अपने आप enable करता है |
| `audio.target_resolution` | int | null | Legacy override; automatic fake stream model family की minimal token geometry इस्तेमाल करता है |
| `audio.sample_rate` | int | 16000 | Audio extraction के लिए target sample rate |
| `audio.channels` | int | 1 | Audio channels की संख्या (1=mono, 2=stereo) |
| `audio.bucket_strategy` | string | "duration" | Audio samples के लिए bucketing strategy |
| `audio.duration_interval` | float | 3.0 | Bucket grouping के लिए duration interval (seconds) |
| `audio.max_duration_seconds` | float | null | अधिकतम audio duration (लंबी files skip होंगी) |
| `audio.truncation_mode` | string | "beginning" | लंबे audio को कैसे truncate करें: "beginning", "end", "random" |

### Audio Captions (Hugging Face)
Hugging Face audio datasets के लिए, आप यह निर्दिष्ट कर सकते हैं कि कौन‑से columns caption (prompt) बनाएँ और कौन‑सा column lyrics रखता है:
```json
{
  "config": {
      "audio_caption_fields": ["prompt", "tags"],
      "lyrics_column": "lyrics"
  }
}
```
*   `audio_caption_fields`: कई columns को जोड़कर text prompt बनाता है (text encoder द्वारा उपयोग किया जाता है)।
*   `lyrics_column`: lyrics के column को निर्दिष्ट करता है (lyric encoder द्वारा उपयोग किया जाता है)।

Metadata discovery के दौरान loader प्रत्येक file के लिए `sample_rate`, `num_samples`, `num_channels`, और `duration_seconds` रिकॉर्ड करता है। CLI में bucket reports अब **samples** में बोलते हैं न कि **images** में, और empty‑dataset diagnostics active `bucket_strategy`/`duration_interval` (और किसी भी `max_duration_seconds` सीमा) को सूचीबद्ध करेंगे ताकि आप logs में जाए बिना intervals tune कर सकें।

### `type`

- **Values:** `aws` | `local` | `memory` | `csv` | `huggingface` | `webshart`
- **Description:** इस dataset के लिए storage backend (local, memory, csv या cloud) तय करता है।

### Memory (tmpfs और RAM disk) backends

`type: "memory"` Linux tmpfs या native macOS RAM disk पर आधारित `LocalDataBackend` subclass `MemoryDataBackend` का उपयोग करता है। यह केवल `dataset_type: "text_embeds"` या `dataset_type: "image_embeds"` वाली cache-storage entries के लिए उपलब्ध है; primary image, video, audio, conditioning और evaluation datasets इसका उपयोग नहीं कर सकते। SimpleTuner एक अलग खाली filesystem mount करता है और configured `cache_dir` मौजूद होने पर उसे copy करता है। Run के दौरान read और write memory-resident copy का उपयोग करते हैं और filesystem release होने पर discard हो जाते हैं; बदलाव `cache_dir` में sync नहीं किए जाते।

```json
{
  "id": "memory-vae-cache",
  "type": "memory",
  "dataset_type": "image_embeds",
  "cache_dir": "/cache/vae",
  "memory_filesystem_path": "/tmp/simpletuner-memory/vae",
  "memory_filesystem_size": "512G",
  "memory_filesystem_sudo": false
}
```

- `memory_filesystem_path`: वैकल्पिक खाली mount directory। Default OS temporary directory में `simpletuner-memory/<dataset id>` है। यह और `cache_dir` overlap नहीं होने चाहिए और एक-दूसरे के भीतर नहीं होने चाहिए।
- `memory_filesystem_size`: Memory filesystem capacity, जैसे `512G`। Linux पर यह optional है, जहाँ default tmpfs capacity लागू होती है और `80%` जैसे percentages स्वीकार होते हैं। macOS पर यह required है और percentage के बजाय byte size होना चाहिए; SimpleTuner इसे `hdiutil` के लिए 512-byte sectors में बदलता है।
- `memory_filesystem_sudo`: केवल Linux। `true` होने पर `mount` और `umount` को `sudo -n` से चलाता है। Root के रूप में चलाते समय इसे `false` रखें। Enable करने से पहले passwordless non-interactive sudo configured होना चाहिए। macOS RAM disks इस option के बिना `hdiutil` और `diskutil` उपयोग करते हैं।

Memory backends के लिए Linux या macOS और मौजूदा cache तथा training के दौरान लिखे गए सभी embeddings को रखने लायक RAM या swap आवश्यक है। ये high-memory systems पर बड़े latent या text-embedding caches के repeated reads bottleneck होने पर उपयोगी हैं। मौजूदा cache को preload करने से startup time बढ़ता है; खाली cache से शुरू करने के लिए खाली या अनुपस्थित `cache_dir` उपयोग करें।

### `conditioning_type`

- **Values:** `controlnet` | `mask` | `reference_strict` | `reference_loose`
- **Description:** `conditioning` dataset के लिए conditioning का प्रकार बताता है।
  - **controlnet**: ControlNet conditioning inputs for control signal training.
  - **mask**: inpainting training के लिए binary masks.
  - **reference_strict**: strict pixel alignment वाले reference images (Qwen Edit जैसे edit models के लिए)।
  - **reference_loose**: loose alignment वाले reference images.
- **Flow-DPO note:** `reference_strict` को [Flow-DPO](experimental/FLOW_DPO.hi.md) भी हर preferred training sample के rejected/lose image latents के लिए उपयोग करता है।

### `source_dataset_id`

- **केवल `dataset_type=conditioning` पर लागू** और `conditioning_type` `reference_strict`, `reference_loose`, या `mask` हो
- **Description:** conditioning dataset को उसके source image/video dataset से pixel alignment के लिए जोड़ता है। सेट होने पर SimpleTuner source dataset से metadata duplicate करता है ताकि conditioning images उनके targets से align हों।
- **Note:** strict alignment modes के लिए आवश्यक; loose alignment के लिए वैकल्पिक।

### `conditioning_data`

- **Values:** conditioning dataset का `id` या `id` values का array
- **Description:** [ControlNet guide](CONTROLNET.md) में बताए अनुसार, `image` dataset को उसके ControlNet या image mask data के साथ इस विकल्प से pair किया जा सकता है।
- **Note:** यदि आपके पास कई conditioning datasets हैं, तो आप उन्हें `id` values के array के रूप में दे सकते हैं। Flux Kontext ट्रेन करते समय, यह conditions के बीच random switching या multi‑image compositing tasks के लिए inputs stitch करने की अनुमति देता है।
- **Flow-DPO:** [`--distillation_method=flow_dpo`](experimental/FLOW_DPO.hi.md) इस्तेमाल करते समय यहां `reference_strict` conditioning dataset pair करें।

### `data_transforms`

- **Values:** एक transform object या transform objects का array
- **Description:** Normal dataloader setup शुरू होने से पहले source dataset को एक या अधिक generated training datasets में expand करता है। Generated datasets को regular primary datasets की तरह treat किया जाता है, जब तक transform explicitly metadata clone न मांगे।
- **Audio identity transfer:** `{"task": "identity_transfer", "method": "rvc"}` `dataset_type: "audio"` backends के लिए उपलब्ध है। यह voice identity transfer के लिए generated audio split तैयार करता है और output directory में cached voice artifacts तथा generated files रखता है। देखें [Voice Cloning Data Transforms](experimental/VOICE_CLONING.hi.md)।
- **Identity data:** Convert की जाने वाली music audio backend के `instance_data_dir` में रखें, target voice examples `model.identity_data_dir` में रखें, और generated split path `target.instance_data_dir` में रखें।
- **Stem debugging:** `model.identity_stem_debug_dir` set करने पर RVC training में सच में इस्तेमाल हुए separated identity `vocals.wav` और `no_vocals.wav` previews बचाए जाते हैं। Output में instruments voice का हिस्सा लगें तो separation result जांचने के लिए इसका उपयोग करें।
- **Status:** Experimental implementation cache manifest checks, Hub artifact reuse/push through the `huggingface-hub-rvc` artifact layout, DDP-aware startup sharding, local RVC logs, और compact SimpleTuner voice-transfer trainer/converter देती है। Full-song remix mode vocal separation के लिए Demucs इस्तेमाल करता है; vocal-stem mode में separation की जरूरत नहीं है।

### `instance_data_dir` / `aws_data_prefix`

- **Local:** filesystem पर डेटा का path.
- **AWS:** bucket में डेटा का S3 prefix. `aws_data_prefix` एक prefix के लिए string हो सकता है, या उसी bucket में कई prefixes scan करने के लिए strings की list हो सकता है.

### `caption_strategy`

- **textfile** requires कि image.png के साथ उसी डायरेक्टरी में image.txt हो, जिसमें एक या अधिक captions नई पंक्तियों से अलग किए गए हों। ये image+text pairs **एक ही डायरेक्टरी में** होने चाहिए।
- **instanceprompt** requires कि `instance_prompt` का मान दिया जाए, और यह हर image के caption के लिए **केवल** यही मान उपयोग करेगा।
- **filename** फ़ाइल‑नाम का cleaned‑up संस्करण caption के रूप में उपयोग करेगा, जैसे underscores को spaces से बदलकर।
- **parquet** captions को parquet table से खींचता है जिसमें बाकी image metadata होता है। इसे कॉन्फ़िगर करने के लिए `parquet` फ़ील्ड का उपयोग करें। देखें [Parquet caption strategy](#parquet-caption-strategy-json-lines-datasets)।
- **webshart** Webshart shard metadata से captions पढ़ता है और `type: "webshart"` के साथ `metadata_backend: "webshart"` requires करता है।

`textfile` और `parquet` दोनों multi‑captions सपोर्ट करते हैं:
- textfiles नई पंक्तियों पर split होते हैं। हर नई पंक्ति अलग caption होगी।
- parquet tables में field iterable type हो सकता है।

**संरचित JSON कैप्शन।** अगर पूरा कैप्शन एक JSON ऑब्जेक्ट है और उसके `high_level_description` फ़ील्ड का मान एक स्ट्रिंग है, तो SimpleTuner उसे समर्थित T5 XXL, UMT5, Qwen, Gemma और Mistral एन्कोडर की इनपुट सीमा में समायोजित करता है। इसमें विशेष टोकन और प्रॉम्प्ट टेम्पलेट भी गिने जाते हैं। सीमा के अंदर के कैप्शन का मूल फ़ॉर्मैट बना रहता है। लंबे कैप्शन में पहले अतिरिक्त खाली जगह हटती है, फिर ज़रूरत के अनुसार मेटाडेटा, शैली के विवरण और दृश्य के पूरे तत्व हटते हैं। विवरण को सबसे अंत में छोटा किया जाता है। अगर खाली विवरण वाला JSON ऑब्जेक्ट भी सीमा में नहीं समाता, तो एन्कोडिंग में त्रुटि आती है। T5 या Qwen के साथ CLIP का इस्तेमाल करने वाले मॉडल में भी CLIP के इनपुट का व्यवहार पहले जैसा रहता है।

### `disable_multiline_split`

- जब `true` पर सेट किया जाता है, तो caption text files को newlines द्वारा multiple caption variants में split होने से रोकता है।
- उपयोगी जब आपके captions में intentional line breaks हों जिन्हें एक single caption के रूप में संरक्षित रखना हो।
- Default: `false` (captions newlines द्वारा split होते हैं)

### `caption_shuffle`

Data augmentation के लिए tag-based captions के deterministic shuffled variants generate करता है। यह model को सिखाता है कि tag order महत्वपूर्ण नहीं है और specific tag sequences पर overfitting कम करता है।

**Configuration:**

```json
{
  "caption_shuffle": {
    "enable": true,
    "count": 3,
    "seed": 42,
    "split_on": "comma",
    "position_start": 1,
    "include_original": true
  }
}
```

**Parameters:**

- `enable` (bool): Caption shuffling enable करना है या नहीं। Default: `false`
- `count` (int): प्रति caption generate करने के लिए shuffled variants की संख्या। Default: `1`
- `seed` (int): Deterministic shuffling के लिए seed। यदि specify नहीं किया गया, तो global `--seed` value उपयोग होता है।
- `split_on` (string): Captions को tags में split करने के लिए delimiter। Options: `comma`, `space`, `period`। Default: `comma`
- `position_start` (int): पहले N tags को उनकी original position में रखें (subject/style tags को पहले रखने के लिए उपयोगी)। Default: `0`
- `include_original` (bool): Shuffled variants के साथ unshuffled original caption include करना है या नहीं। Default: `true`

**Example:**

`split_on: "comma"`, `position_start: 1`, `count: 2` के साथ:

- Original: `"dog, running, park, sunny day"`
- Result: `["dog, running, park, sunny day", "dog, park, sunny day, running", "dog, sunny day, running, park"]`

पहला tag "dog" fixed रहता है जबकि बाकी tags shuffle होते हैं।

**Notes:**

- Shuffling text embed pre-caching के दौरान apply होता है, इसलिए सभी variants एक बार में calculate होते हैं।
- Training के दौरान, प्रति sample एक variant randomly select होता है।
- यदि caption में `position_start + 2` से कम tags हैं, तो shuffling skip होता है (shuffle करने के लिए कुछ meaningful नहीं)।
- जब `include_original: false` लेकिन shuffling possible नहीं है, तो warning के साथ original include होता है।

### `metadata_backend`

- **Values:** `discovery` | `parquet` | `huggingface` | `webshart`
- **Description:** dataset preparation के दौरान SimpleTuner image dimensions और अन्य metadata कैसे खोजेगा।
  - **discovery** (डिफ़ॉल्ट): वास्तविक image files को स्कैन करके dimensions पढ़ता है। किसी भी storage backend पर काम करता है लेकिन बड़े datasets के लिए धीमा हो सकता है।
  - **parquet**: parquet/JSONL फ़ाइल में `width_column` और `height_column` से dimensions पढ़ता है, file access skip करता है। देखें [Parquet caption strategy](#parquet-caption-strategy-json-lines-datasets)।
  - **huggingface**: Hugging Face datasets से metadata उपयोग करता है। देखें [Hugging Face Datasets Support](#hugging-face-datasets-support)।
  - **webshart**: Webshart shard metadata उपयोग करता है, जिसमें logical-sample aspect buckets और captions शामिल हैं, image bytes scan किए बिना।
- **Note:** `parquet` उपयोग करते समय `parquet` block में `width_column` और `height_column` कॉन्फ़िगर करना आवश्यक है। इससे बड़े datasets के लिए startup काफ़ी तेज़ हो जाता है।

### `metadata_update_interval`

- **Values:** Integer (seconds)
- **Description:** प्रशिक्षण के दौरान dataset metadata को कितनी बार refresh करना है (seconds में)। लंबे प्रशिक्षण में बदलते datasets के लिए उपयोगी।
- **Default:** trainer के `--metadata_update_interval` argument पर fallback करता है।

### Cropping Options

दोनों विकल्प डिफ़ॉल्ट रूप से बंद हैं और इनके लिए TrainingSample 0.5 या नया संस्करण चाहिए। विकल्प बदलने पर मौजूदा डिस्कवरी मेटाडेटा फिर बनाएँ। डेटासेट व्यूअर में इमेज खोलकर **Inspect pixels** चुनें। इससे मूल ग्रिड, एक समान रंग और लगभग सफेद या काले पिक्सेल का प्रतिशत दिखता है।

- `align_pixel_grid` पिक्सेल ट्रेनिंग या VAE एन्कोडिंग से पहले मूल स्केल पर पूरे सेल रखता है। सैंपल के मेटाडेटा में `pixel_size` दें या ऐसी इमेज इस्तेमाल करें जिसमें दोनों अक्षों पर रंग की स्पष्ट सीमाएँ बार-बार आती हों। सेंटर या रैंडम क्रॉप चुनें और लक्ष्य की चौड़ाई व ऊँचाई सेल के आकार के गुणज रखें। आकार बदलने, अस्पष्ट ग्रिड या अधूरे सेल की अनुमति नहीं है। रेफ़रेंस का कैनवास मूल इमेज जैसा होना चाहिए।
- `exclude_uniform_images` फ़ाइल मिटाए बिना उन लक्ष्य इमेज को छोड़ देता है जिनके सभी पिक्सेल का RGB मान एक ही है। डिस्कवरी में डिकोड किए गए पिक्सेल जाँचे जाते हैं। Webshart में `sampling_policy` देना ज़रूरी है। बैच लोड करते समय उसी रैंक से दूसरी पंक्तियाँ ली जाती हैं, इसलिए मान्य सैंपल दोहराए जा सकते हैं। सफेद और काले पिक्सेल की सीमा अलग है।
- पिक्सेल आकार से कंडीशन किए गए HDiT+ के लिए इमेज डेटासेट में `pixel_size` को धनात्मक पूर्णांक रखें। हर सैंपल के अपने लेबल को प्राथमिकता मिलती है। सामान्य इमेज के लिए `1` रखने पर आकार बदल सकते हैं और सेल के भीतर भिन्नता पर कोई पेनल्टी नहीं लगती। बड़े मान मूल पिक्सेल में वर्गाकार सेल की भुजा बताते हैं और मूल स्केल पर क्रॉप करना ज़रूरी है। इसे छोड़ने पर बिना लेबल वाली इमेज का ग्रिड अपने आप पता लगाया जाता है।
- `crop`: image cropping सक्षम/अक्षम करता है।
- `crop_style`: cropping शैली चुनता है (`random`, `center`, `corner`, `face`)।
- `crop_aspect`: cropping aspect चुनता है (`closest`, `random`, `square` या `preserve`)।
- `crop_aspect_buckets`: जब `crop_aspect` `closest` या `random` हो, तो इस सूची से bucket चुना जाएगा। डिफ़ॉल्ट रूप से सभी buckets उपलब्ध हैं (unlimited upscaling अनुमति)। केवल फ़्लोटिंग-पॉइंट अनुपातों की सूची से `random` चयन करते समय ही `max_upscale_threshold` उपलब्ध बकेट को फ़िल्टर करता है।

### `resolution`

डेटासेट की मूल ID बनाए रखने के लिए एक संख्या या संख्यात्मक स्ट्रिंग दें। एक ही स्रोत को कई आकारों पर प्रशिक्षित करने के लिए `resolution` में कम से कम एक मान वाली सूची दें। WebUI में मानों को कॉमा से अलग करें, जैसे `768, 1024`। सभी आकारों का `resolution_type` एक ही होता है। उदाहरण के लिए, `area` के साथ `[0.5, 1.0]` इस्तेमाल करें।

```json
{
  "id": "photos",
  "type": "local",
  "instance_data_dir": "data/photos",
  "resolution_type": "pixel_area",
  "resolution": [768, 1024, 768],
  "cache_dir_vae": "cache/vae/photos"
}
```

इससे क्रम से `photos-768` और `photos-1024` बनते हैं। बाकी सेटिंग्स समान रहती हैं और VAE कैश अलग-अलग `cache/vae/photos/768` और `cache/vae/photos/1024` में रहते हैं। दोहराए गए मान केवल एक बार गिने जाते हैं। एक मान वाली सूची में भी ID के अंत में आकार जुड़ता है। पथ में आकार की जगह चुनने के लिए `cache/vae/{resolution}/photos` जैसा पथ दें। `text_embeds` और `image_embeds` साझा रहते हैं। कंडीशनिंग डेटा के लिए दोनों प्रविष्टियों में एक ही सूची दें और कंडीशनिंग डेटासेट की मूल ID का संदर्भ दें।

इस उदाहरण में `cache_file_suffix` को `buckets` पर सेट करने से `buckets-768` और `buckets-1024` बनते हैं। सफ़िक्स में आकार की जगह चुनने के लिए `{resolution}` का उपयोग करें। S3 के लिए `cache_dir_vae` में बकेट के सापेक्ष प्रीफ़िक्स दें। अगर `aws_data_prefix` में कई स्रोत प्रीफ़िक्स हैं, तो बकेट के इंडेक्स और मेटाडेटा पहले प्रीफ़िक्स में सहेजे जाते हैं। एक ही नाम वाली फ़ाइलों को अलग रखने के लिए VAE कैश की हर कुंजी में उसका स्रोत प्रीफ़िक्स बना रहता है।

- **resolution_type=area:** final image size megapixel count पर निर्भर है — यहाँ 1.05 का मान 1024^2 (1024x1024) कुल pixel area के आसपास aspect buckets देगा, ~1_050_000 pixels।
- **resolution_type=pixel_area:** `area` जैसा, लेकिन megapixels की जगह pixels में मापा जाता है। यहाँ 1024 का मान 1024^2 (1024x1024) कुल pixel area के आसपास aspect buckets देगा, ~1_050_000 pixels।
- **resolution_type=pixel:** final image size का छोटा edge इस मान पर निर्धारित होगा।

> **NOTE**: images upscale, downscale या crop हों, यह `minimum_image_size`, `maximum_target_size`, `target_downsample_size`, `crop`, और `crop_aspect` के मानों पर निर्भर करता है।

### `minimum_image_size`

- जिन images का आकार इस मान से नीचे गिरता है, उन्हें training से **exclude** किया जाएगा।
- जब `resolution` megapixels में मापा जाए (`resolution_type=area`), तो यह भी megapixels में होना चाहिए (उदा. 1024x1024 **area** से छोटे images को exclude करने के लिए `1.05` megapixels)।
- जब `resolution` pixels में मापा जाए, तो यहाँ भी वही unit उपयोग करें (उदा. छोटे edge length में 1024px से छोटे images को exclude करने के लिए `1024`)।
- **Recommendation**: `minimum_image_size` को `resolution` के बराबर रखें, जब तक आप खराब upscaling वाले images पर training का जोखिम नहीं लेना चाहते।

### `minimum_aspect_ratio`

- **Description:** image का न्यूनतम aspect ratio। यदि image का aspect ratio इस मान से कम है, तो उसे training से exclude किया जाएगा।
- **Note**: यदि exclude होने वाली images की संख्या बहुत अधिक है, तो startup में समय अधिक लग सकता है क्योंकि trainer उन्हें scan और bucket करने की कोशिश करेगा यदि वे bucket lists में नहीं हैं।

> **Note**: एक बार dataset के लिए aspect और metadata lists बन जाने के बाद, `skip_file_discovery="vae aspect metadata"` उपयोग करने से startup पर dataset स्कैन नहीं होगा और बहुत समय बच जाएगा।

### `maximum_aspect_ratio`

- **Description:** image का अधिकतम aspect ratio। यदि image का aspect ratio इस मान से अधिक है, तो उसे training से exclude किया जाएगा।
- **Note**: यदि exclude होने वाली images की संख्या बहुत अधिक है, तो startup में समय अधिक लग सकता है क्योंकि trainer उन्हें scan और bucket करने की कोशिश करेगा यदि वे bucket lists में नहीं हैं।

> **Note**: एक बार dataset के लिए aspect और metadata lists बन जाने के बाद, `skip_file_discovery="vae aspect metadata"` उपयोग करने से startup पर dataset स्कैन नहीं होगा और बहुत समय बच जाएगा।

### `conditioning`

- **Values:** conditioning कॉन्फ़िगरेशन objects की array
- **Description:** source images से conditioning datasets स्वतः बनाता है। प्रत्येक conditioning type एक अलग dataset बनाता है जिसे ControlNet training या अन्य conditioning tasks में उपयोग किया जा सकता है।
- **Note:** निर्दिष्ट होने पर SimpleTuner `{source_id}_conditioning_{type}` जैसे IDs के साथ conditioning datasets स्वतः बनाएगा।

हर conditioning object में शामिल हो सकता है:
- `type`: generate होने वाला conditioning type (required)
- `params`: type‑specific parameters (optional)
- `captions`: generated dataset के लिए caption strategy (optional)
  - `false` हो सकता है (कोई captions नहीं)
  - एक string (सभी images के लिए instance prompt के रूप में)
  - strings की array (हर image के लिए randomly चुनी जाती है)
  - यदि छोड़ा जाए, तो source dataset के captions उपयोग होंगे

#### Available Conditioning Types

##### `superresolution`
Super‑resolution training के लिए images के low‑quality संस्करण बनाता है:
```json
{
  "type": "superresolution",
  "blur_radius": 2.5,
  "blur_type": "gaussian",
  "add_noise": true,
  "noise_level": 0.03,
  "jpeg_quality": 85,
  "downscale_factor": 2
}
```

##### `sdr` / `logc3_sdr`
Paired conditioning datasets के लिए SDR/reference conditioning images बनाता है। Default `rec709` transform पहले से SDR Rec.709 inputs को normalize और clamp करता है, जो LTX-2 HDR IC-LoRA reference-conditioning path से मेल खाता है:
```json
{
  "type": "sdr",
  "conditioning_type": "reference_strict",
  "transform": "rec709",
  "input_scale": 1.0,
  "exposure": 0.0,
  "captions": false
}
```
Decoded source values linear हों और display SDR proxy चाहिए तो `transform: "srgb"` उपयोग करें। LogC3-encoded samples जानबूझकर चाहिए तभी `transform: "logc3"` (या `logc3_sdr` alias) उपयोग करें। `input_scale` exposure से पहले apply होता है और decoded values को normalize करने की जरूरत होने पर उपयोगी है। यह generator अभी उन image samples पर काम करता है जिन्हें SimpleTuner image backend decode कर सकता है।

##### `jpeg_artifacts`
Artifact removal training के लिए JPEG compression artifacts बनाता है:
```json
{
  "type": "jpeg_artifacts",
  "quality_mode": "range",
  "quality_range": [10, 30],
  "compression_rounds": 1,
  "enhance_blocks": false
}
```

##### `depth` / `depth_midas`
DPT models से depth maps बनाता है:
```json
{
  "type": "depth_midas",
  "model_type": "DPT"
}
```
**Note:** Depth generation के लिए GPU चाहिए और यह main process में चलता है, जो CPU‑based generators की तुलना में धीमा हो सकता है।

##### `random_masks` / `inpainting`
Inpainting training के लिए random masks बनाता है:
```json
{
  "type": "random_masks",
  "mask_types": ["rectangle", "circle", "brush", "irregular"],
  "min_coverage": 0.1,
  "max_coverage": 0.5,
  "output_mode": "mask"
}
```

##### `canny` / `edges`
Canny edge detection maps बनाता है:
```json
{
  "type": "canny",
  "low_threshold": 100,
  "high_threshold": 200
}
```

इन conditioning datasets के उपयोग के लिए अधिक विवरण [ControlNet guide](CONTROLNET.md) में देखें।

#### Examples

##### Video dataset

Video dataset (उदा. mp4) वीडियो फ़ाइलों का फ़ोल्डर होना चाहिए और captions स्टोर करने के सामान्य तरीकों का उपयोग करना चाहिए।

```json
[
  {
    "id": "disney-black-and-white",
    "type": "local",
    "dataset_type": "video",
    "crop": false,
    "resolution": 480,
    "minimum_image_size": 480,
    "maximum_image_size": 480,
    "target_downsample_size": 480,
    "resolution_type": "pixel_area",
    "cache_dir_vae": "cache/vae/ltxvideo/disney-black-and-white",
    "instance_data_dir": "datasets/disney-black-and-white",
    "disabled": false,
    "caption_strategy": "textfile",
    "metadata_backend": "discovery",
    "repeats": 0,
    "video": {
        "num_frames": 125,
        "min_frames": 125
    }
  },
  {
    "id": "text-embeds",
    "type": "local",
    "dataset_type": "text_embeds",
    "default": true,
    "cache_dir": "cache/text/ltxvideo",
    "disabled": false,
    "write_batch_size": 128
  }
]
```

- `video` subsection में हम निम्न keys सेट कर सकते हैं:
  - `num_frames` (optional, int) यह बताता है कि हम कितने frames पर training करेंगे।
    - 25 fps पर 125 frames = 5 seconds का वीडियो, standard output। यही आपका target होना चाहिए।
  - `min_frames` (optional, int) training के लिए स्वीकार्य न्यूनतम video length निर्धारित करता है।
    - यह कम से कम `num_frames` के बराबर होना चाहिए। इसे सेट न करने पर यह बराबर माना जाएगा।
  - `max_frames` (optional, int) training के लिए स्वीकार्य अधिकतम video length निर्धारित करता है।
  - `is_i2v` (optional, bool) यह तय करता है कि dataset पर i2v training की जाएगी या नहीं।
    - LTX के लिए यह डिफ़ॉल्ट रूप से True होता है। आप इसे disable कर सकते हैं।
  - `bucket_strategy` (optional, string) यह तय करता है कि videos को buckets में कैसे समूहित किया जाए:
    - `aspect_ratio` (डिफ़ॉल्ट): केवल spatial aspect ratio के आधार पर buckets (उदा. `1.78`, `0.75`)। image datasets जैसा व्यवहार।
    - `resolution_frames`: resolution और frame count के आधार पर `WxH@F` फ़ॉर्मैट में buckets (उदा. `1920x1080@125`)। अलग resolutions और durations वाले datasets के लिए उपयोगी।
  - `frame_interval` (optional, int) जब `bucket_strategy: "resolution_frames"` उपयोग हो, तो frame counts को इस मान के निकटतम गुणज तक नीचे round किया जाता है। इसे आपके मॉडल के required frame count factor पर सेट करें (कुछ models को `num_frames - 1` का किसी मान से divisible होना आवश्यक होता है)।

**Automatic Frame Count Adjustment:** SimpleTuner automatically आपके videos की frame counts को model-specific constraints को पूरा करने के लिए adjust करता है। उदाहरण के लिए, LTX-2 को frame counts की आवश्यकता है जो `frames % 8 == 1` (जैसे 49, 57, 65, 73, 81, आदि) को satisfy करते हैं। यदि आपके videos में अलग frame counts हैं (जैसे 119 frames), तो वे automatically nearest valid frame count (जैसे 113 frames) तक trim कर दिए जाते हैं। adjustment के बाद `min_frames` से कम हो जाने वाले videos को warning message के साथ skip किया जाता है। यह automatic adjustment training errors को prevent करता है और किसी configuration की आवश्यकता नहीं है।

**Note:** `bucket_strategy: "resolution_frames"` के साथ `num_frames` सेट करने पर आपको केवल एक frame bucket मिलेगा और `num_frames` से छोटे videos discard होंगे। यदि आप कम discards के साथ multiple frame buckets चाहते हैं, तो `num_frames` unset रखें।

Mixed‑resolution video datasets के लिए `resolution_frames` bucketing का उदाहरण:

```json
{
  "id": "mixed-resolution-videos",
  "type": "local",
  "dataset_type": "video",
  "resolution": 720,
  "resolution_type": "pixel_area",
  "instance_data_dir": "datasets/videos",
  "video": {
      "bucket_strategy": "resolution_frames",
      "frame_interval": 25,
      "min_frames": 25,
      "max_frames": 250
  }
}
```

यह कॉन्फ़िगरेशन `1280x720@100`, `1920x1080@125`, `640x480@75` जैसी buckets बनाएगा। Videos को उनकी training resolution और frame count के आधार पर group किया जाता है (निकटतम 25 frames पर rounded)।


##### Configuration
```json
{
    "minimum_image_size": 1024,
    "resolution": 1024,
    "resolution_type": "pixel"
}
```
##### Outcome
- जिन images का छोटा edge **1024px** से कम है, वे पूरी तरह training से exclude होंगी।
- `768x1024` या `1280x768` जैसी images exclude होंगी, लेकिन `1760x1024` और `1024x1024` नहीं।
- कोई image upsample नहीं होगी, क्योंकि `minimum_image_size` `resolution` के बराबर है

##### Configuration
```json
{
    "minimum_image_size": 1024,
    "resolution": 1024,
    "resolution_type": "pixel_area"
}
```
##### Outcome
- image का total area (width * height) यदि minimum area (1024 * 1024) से कम है तो उसे training से exclude किया जाएगा।
- `1280x960` जैसी images exclude **नहीं** होंगी क्योंकि `(1280 * 960)` `(1024 * 1024)` से बड़ा है
- कोई image upsample नहीं होगी, क्योंकि `minimum_image_size` `resolution` के बराबर है

##### Configuration
```json
{
    "minimum_image_size": 0,
    "resolution": 1024,
    "resolution_type": "pixel",
    "crop": false
}
```

आप `minimum_image_size` को छोड़ भी सकते हैं।

##### Outcome
- images का छोटा edge 1024px पर लाते हुए उनका aspect ratio बनाए रखा जाएगा
- size के आधार पर कोई image exclude नहीं होगी
- छोटी images को naive `PIL.resize` methods से upsample किया जाएगा, जो अच्छे नहीं दिखते
  - upscaling से बचने की सिफ़ारिश है जब तक कि training से पहले आप अपनी पसंद के upscaler से इसे हाथ से न करें

### `maximum_image_size` and `target_downsample_size`

Images cropping से पहले resize नहीं होतीं **जब तक** `maximum_image_size` और `target_downsample_size` दोनों सेट न हों। यानी, `4096x4096` image सीधे `1024x1024` target तक crop होगी, जो अनचाहा हो सकता है।

- `maximum_image_size` वह threshold बताता है जिसके बाद resizing शुरू होगी। यदि images इससे बड़ी हैं तो cropping से पहले downsample होंगी।
- `target_downsample_size` बताता है कि resample के बाद और crop से पहले image कितनी बड़ी होगी।

#### Examples

##### Configuration
```json
{
    "resolution_type": "pixel_area",
    "resolution": 1024,
    "maximum_image_size": 1536,
    "target_downsample_size": 1280,
    "crop": true,
    "crop_aspect": "square"
}
```

##### Outcome
- जिन images का pixel area `(1536 * 1536)` से बड़ा है, उन्हें resize करके उनका pixel area लगभग `(1280 * 1280)` किया जाएगा, जबकि उनका original aspect ratio बना रहेगा
- final image size को random‑cropped करके `(1024 * 1024)` pixel area बनाया जाएगा
- उदा. 20 megapixel datasets पर training के लिए उपयोगी, जिन्हें cropping से पहले पर्याप्त रूप से resize करना जरूरी हो ताकि scene context का भारी नुकसान न हो (जैसे किसी व्यक्ति की तस्वीर को केवल टाइल वॉल या blurry background के छोटे हिस्से तक crop कर देना)

### `max_upscale_threshold`

जब `crop` चालू हो, `crop_aspect` का मान `random` हो और आस्पेक्ट रेशियो फ़्लोट की सूची में दिए गए हों, तब SimpleTuner उपलब्ध बकेट फ़िल्टर करता है। बकेट तभी चुना जा सकता है जब लक्ष्य की चौड़ाई और ऊँचाई, दोनों अपने-अपने मूल आयाम के `1 + max_upscale_threshold` गुना के भीतर हों। हर अक्ष पर 20% तक बढ़ाने के लिए `0.2` दें। डिफ़ॉल्ट `null` पर सभी बकेट उपलब्ध रहते हैं।

वेट वाले रैंडम बकेट, `closest` और बाकी क्रॉप मोड इस फ़िल्टर को छोड़ देते हैं। मान्य क्रॉप मेटाडेटा मिलने पर SimpleTuner उसी का दोबारा इस्तेमाल करता है। अगर फ़िल्टर के बाद कोई बकेट न बचे, तो SimpleTuner वर्गाकार क्रॉप इस्तेमाल करता है, जो तय सीमा से बड़ा हो सकता है।

#### Examples

##### Configuration
```json
{
    "resolution": 1024,
    "resolution_type": "pixel",
    "crop": true,
    "crop_aspect": "random",
    "crop_aspect_buckets": [1.0, 0.5, 2.0],
    "max_upscale_threshold": null
}
```

##### Outcome
- कॉन्फ़िगर किए गए तीनों बकेट उपलब्ध हैं। वर्गाकार बकेट चुने जाने पर 256×256 इमेज बढ़कर 1024×1024 हो जाती है।

##### Configuration
```json
{
    "resolution": 1024,
    "resolution_type": "pixel",
    "crop": true,
    "crop_aspect": "random",
    "crop_aspect_buckets": [1.0, 0.5, 2.0],
    "max_upscale_threshold": 0.2
}
```

##### Outcome
- 850×850 इमेज के लिए हर लक्ष्य भुजा अधिकतम 1020 पिक्सेल हो सकती है। तीनों बकेट को 1024 पिक्सेल की ऊँचाई चाहिए, इसलिए SimpleTuner 1024×1024 का वर्गाकार क्रॉप इस्तेमाल करता है।
- 854×854 इमेज के लिए हर लक्ष्य भुजा अधिकतम 1024.8 पिक्सेल हो सकती है। `1.0` (1024×1024) और `0.5` (512×1024) बकेट फ़िल्टर पार करते हैं। `2.0` (2048×1024) बकेट चौड़ाई की सीमा पार करता है।

---

### `prepend_instance_prompt`

- सक्षम होने पर, सभी captions की शुरुआत में `instance_prompt` मान जोड़ा जाएगा।

### `only_instance_prompt`

- `prepend_instance_prompt` के अतिरिक्त, पूरे dataset के सभी captions को एक ही phrase या trigger word से बदल देता है।

### `timestep_sampling_offset`

- इस dataset के flow-matching timestep sampling को अधिक या कम noise स्तरों की ओर स्थानांतरित करता है। यह डिफ़ॉल्ट logit-normal (sigmoid) schedule पर लागू होता है।
- **ऋणात्मक** मान sampling को कम-noise timesteps की ओर झुकाता है, जिससे प्रशिक्षण बारीक विवरण (जैसे क्लोज़-अप या texture-प्रधान data) पर केंद्रित होता है। **धनात्मक** मान अधिक-noise timesteps की ओर झुकाता है, जिससे समग्र संरचना (जैसे फ़ुल-बॉडी या रचना-प्रधान data) पर ध्यान केंद्रित होता है।
- यह मान sigmoid से पहले के normal sample में जोड़ा जाता है; उपयोगी मात्राएँ आमतौर पर `-1.0` से `1.0` के बीच होती हैं। डिफ़ॉल्ट `0.0` है (कोई bias नहीं, मूल व्यवहार के समान)।
- चूँकि प्रत्येक batch एकल dataset से लिया जाता है, images को semantic granularity के अनुसार अलग-अलग datasets में समूहित करें और प्रत्येक पर `timestep_sampling_offset` सेट करें।

### `repeats`

- यह बताता है कि epoch के दौरान dataset के सभी samples कितनी बार देखे जाते हैं। छोटे datasets का प्रभाव बढ़ाने या VAE cache objects का अधिकतम उपयोग करने के लिए उपयोगी।
- यदि आपके पास 1000 images वाला dataset और 100 images वाला dataset है, तो छोटे dataset को 1000 total images के बराबर लाने के लिए आपको `repeats` `9` **या उससे अधिक** देना चाहिए।

> ℹ️ यह मान Kohya scripts के समान विकल्प से अलग व्यवहार करता है, जहाँ मान 1 का अर्थ no repeats होता है। **SimpleTuner में 0 का अर्थ no repeats है**। Kohya config value से 1 घटाएँ ताकि SimpleTuner के समतुल्य मान मिले; इसी कारण `(dataset_length + repeats * dataset_length)` से **9** प्राप्त होता है।

#### Multi-GPU Training and Dataset Sizing

Multiple GPUs के साथ training करते समय, आपका dataset **effective batch size** को समाहित करने लायक होना चाहिए, जिसकी गणना इस प्रकार है:

```
effective_batch_size = dataset train_batch_size × num_gpus × gradient_accumulation_steps
```

यह per-dataset bucket-sizing requirement है। इसका अर्थ यह नहीं है कि एक accumulation window में हर configured dataset चुना जाता है, और यह mixed sizes वाले optimizer update का exact sample count नहीं बताता।

उदाहरण के लिए, 4 GPUs, dataset `train_batch_size=4`, और `gradient_accumulation_steps=1` के साथ, हर aspect bucket में (repeats लागू होने के बाद) कम से कम **16 samples** चाहिए।

**Important:** यदि आपका dataset कॉन्फ़िगरेशन zero usable batches बनाता है तो SimpleTuner error उठाएगा। error message में दिखाया जाएगा:
- वर्तमान कॉन्फ़िगरेशन मान (batch size, GPU count, repeats)
- किन aspect buckets में samples कम हैं
- प्रत्येक bucket के लिए न्यूनतम required repeats
- सुझाए गए solutions

##### Automatic Dataset Oversubscription

यदि आपका dataset effective batch size से छोटा है और `repeats` स्वतः समायोजित करना चाहते हैं, तो `--allow_dataset_oversubscription` फ़्लैग का उपयोग करें ([OPTIONS.md](OPTIONS.md#--allow_dataset_oversubscription) में दस्तावेज़ित)।

सक्षम होने पर, SimpleTuner:
- हर undersized aspect bucket के लिए आवश्यक न्यूनतम repeats की गणना करेगा
- effective batch size पूरा करने के लिए केवल उन्हीं buckets को pad करेगा
- adjustment दिखाने के लिए warning लॉग करेगा
- **manually‑set repeats का सम्मान करेगा** — यदि आपने dataset config में `repeats` स्पष्ट रूप से सेट किया है, तो auto adjustment skip होगा

यह विशेष रूप से उपयोगी है जब:
- छोटे datasets (< 100 images) पर training हो
- छोटे datasets के साथ उच्च GPU counts उपयोग हों
- अलग batch sizes के साथ experiment कर रहे हों बिना datasets फिर से कॉन्फ़िगर किए

**Example scenario:**
- Dataset: 25 images
- Configuration: 8 GPUs, `train_batch_size=4`, `gradient_accumulation_steps=1`
- Effective batch size: 32 samples चाहिए
- Oversubscription के बिना: Error आएगा
- `--allow_dataset_oversubscription` के साथ: repeats स्वतः 1 पर सेट होंगे (25 × 2 = 50 samples)

### `max_num_samples`

- **विवरण:** Dataset को अधिकतम samples की संख्या तक सीमित करता है। सेट करने पर, पूर्ण dataset से निर्दिष्ट आकार का एक deterministic random subset चुना जाता है।
- **उपयोग का मामला:** बड़े regularization datasets के लिए उपयोगी जहाँ आप छोटे training sets को overwhelm न करने के लिए डेटा का केवल एक हिस्सा उपयोग करना चाहते हैं।
- **Deterministic selection:** Random selection dataset `id` को seed के रूप में उपयोग करता है, जिससे reproducibility के लिए training sessions में समान subset चुना जाना सुनिश्चित होता है।
- **डिफ़ॉल्ट:** `null` (कोई सीमा नहीं, सभी samples उपयोग होते हैं)

#### उदाहरण
```json
{
  "id": "regularization-data",
  "max_num_samples": 1000
}
```

यह dataset से 1000 samples को deterministically select करेगा, जिसमें हर बार training चलाने पर समान selection उपयोग होगी।

### `start_epoch` / `start_step`

- यह schedule करता है कि dataset sampling कब शुरू होगी।
- `start_epoch` (डिफ़ॉल्ट: `1`) epoch number से gate करता है; `start_step` (डिफ़ॉल्ट: `0`) optimizer step (gradient accumulation के बाद) से gate करता है। Samples drawn होने से पहले दोनों conditions पूरी होनी चाहिए।
- कम से कम एक dataset में `start_epoch<=1` **और** `start_step<=1` होना चाहिए; अन्यथा startup पर कोई डेटा उपलब्ध नहीं होगा और training error देगी।
- जिन datasets की start condition कभी पूरी नहीं होती (उदा., `start_epoch` `--num_train_epochs` से आगे), उन्हें skip किया जाएगा और model card में नोट किया जाएगा।
- जब scheduled datasets mid‑run में active होते हैं, तो progress‑bar step estimates approximate हो जाते हैं क्योंकि epoch length बढ़ सकती है।

### `end_epoch` / `end_step`

- यह schedule करता है कि dataset sampling कब **बंद** होगी (`start_epoch`/`start_step` का पूरक)।
- `end_epoch` (डिफ़ॉल्ट: `null` = कोई सीमा नहीं) इस epoch के बाद sampling बंद कर देता है; `end_step` (डिफ़ॉल्ट: `null` = कोई सीमा नहीं) इस optimizer step के बाद sampling बंद कर देता है।
- कोई भी condition समाप्त होने पर dataset बंद हो जाएगा; वे स्वतंत्र रूप से काम करते हैं।
- **Curriculum learning** workflows के लिए उपयोगी जहाँ आप चाहते हैं:
  - पहले low-resolution data पर train करें, फिर high-resolution data पर switch करें।
  - एक निश्चित बिंदु के बाद regularisation data को धीरे-धीरे हटाएं।
  - एक single config file में multi-stage training बनाएं।

**उदाहरण: Curriculum Learning**
```json
[
  {
    "id": "lowres-512",
    "type": "local",
    "dataset_type": "image",
    "instance_data_dir": "/data/512",
    "end_step": 300
  },
  {
    "id": "highres-1024",
    "type": "local",
    "dataset_type": "image",
    "instance_data_dir": "/data/1024",
    "start_step": 301
  }
]
```

इस उदाहरण में, 512px dataset steps 1-300 के लिए उपयोग होता है, फिर 1024px dataset step 301 से आगे संभाल लेता है।

### `is_regularisation_data`

- इसे `is_regularization_data` भी लिखा जा सकता है
- parent-teacher training सक्षम करता है ताकि prediction target दिए गए dataset के लिए frozen base model के परिणाम को प्राथमिकता दे।
  - अधिकांश diffusion families को फिलहाल LyCORIS adapters चाहिए।

### `delete_unwanted_images`

- **Values:** `true` | `false`
- **Description:** सक्षम होने पर, size या aspect ratio filters में fail होने वाली images (उदा. `minimum_image_size` से नीचे या `minimum_aspect_ratio`/`maximum_aspect_ratio` से बाहर) dataset directory से स्थायी रूप से delete कर दी जाती हैं।
- **Warning:** यह destructive है और undo नहीं किया जा सकता। सावधानी से उपयोग करें।
- **Default:** trainer के `--delete_unwanted_images` argument पर fallback करता है (डिफ़ॉल्ट: `false`)।

### `delete_problematic_images`

- **Values:** `true` | `false`
- **Description:** सक्षम होने पर, VAE encoding के दौरान fail होने वाली images (corrupted files, unsupported formats, आदि) dataset directory से स्थायी रूप से delete कर दी जाती हैं।
- **Warning:** यह destructive है और undo नहीं किया जा सकता। सावधानी से उपयोग करें।
- **Default:** trainer के `--delete_problematic_images` argument पर fallback करता है (डिफ़ॉल्ट: `false`)।

नेटिव Webshart मूल शार्ड को सुरक्षित रखता है। Parquet स्ट्रीमिंग प्रशिक्षण में सैंपलर अपठनीय पंक्तियों को शार्ड के उस संस्करण के लिए मेटाडेटा कैश में दर्ज करता है और उसी आस्पेक्ट रेशियो बकेट से उनकी जगह भरता है। आवश्यकता पड़ने पर हर रैंक का बैच पूरा करने के लिए पढ़ने योग्य पंक्ति दोहराई जाती है। यदि पूरा बकेट अपठनीय है तो सभी रैंक उसे छोड़ देते हैं। इंडेक्स वाले डेटासेट में बहिष्करण तैयारी के समय दर्ज होते हैं।

### `delete_nsfw_images`

- **Values:** `true` | `false`
- **Description:** `--enable_nsfw_check` enabled होने पर, NSFW classifier से rejected samples इस backend से delete किए जाते हैं यदि backend deletion support करता है।
- **Warning:** यह destructive है और undo नहीं किया जा सकता। Hugging Face datasets read-only हैं और केवल current run के metadata से हटेंगे।
- **Default:** trainer के `--delete_nsfw_images` argument पर fallback करता है (डिफ़ॉल्ट: `false`)।

<a id="nsfw-classifier-checks-during-vae-caching"></a>

### VAE caching के दौरान NSFW classifier checks

`--enable_nsfw_check=true` सेट करने पर SimpleTuner VAE cache preprocessing के दौरान Hugging Face Transformers image classifiers से training samples scan कर सकता है। Scan bucket discovery के बाद और VAE encoding से पहले होता है, इसलिए rejected samples latents लिखे जाने से पहले current metadata buckets से हट जाते हैं।

Privacy, responsibility, और legal-context notes के लिए [NSFW.hi.md](NSFW.hi.md) देखें।

Scan केवल उन uncached samples पर लागू होता है जिन्हें VAE cache process करने वाला है। Existing VAE cache entries trusted मानी जाती हैं, और `skip_file_discovery=vae` NSFW enforcement bypass करता है क्योंकि trainer मानता है कि dataset user की अपनी policy के अनुसार पहले ही तैयार है। Evaluation datasets scan नहीं होते।

Classifier configuration:
- `--nsfw_check_models` standard Hugging Face Transformers image-classification models की CSV list लेता है। Per-model thresholds `model/repo:threshold=0.5` से जोड़ें।
- Default `Falconsai/nsfw_image_detection:threshold=0.5,AdamCodd/vit-base-nsfw-detector:threshold=0.5` है।
- `trust_remote_code` enabled नहीं होता, और `timm` या custom model code मांगने वाले classifiers supported नहीं हैं।
- `--nsfw_check_min_votes` नियंत्रित करता है कि किसी frame को reject करने के लिए कितने configured models को NSFW verdict देना होगा।

Scope controls:
- `--nsfw_check_backend_types` `all`, `local`, `huggingface`, `csv`, या `aws` जैसे backend `type` values लेता है।
- `--nsfw_check_sample_types` dataset `dataset_type` values लेता है। Default `image,conditioning` है; video datasets scan करने के लिए `video` जोड़ें।
- `--delete_nsfw_images=true` mutable backends से rejected samples delete करता है। Disabled होने पर वे केवल current run के metadata से हटते हैं।

Video और multi-frame samples:
- `--nsfw_check_video_frame_count` नियंत्रित करता है कि कितने frames check होंगे।
- `--nsfw_check_video_frame_selection` `uniform`, `first`, या `middle` हो सकता है।
- `--nsfw_check_video_min_flagged_frames` नियंत्रित करता है कि पूरे sample को reject करने से पहले कितने checked frames reject होने चाहिए।

जब samples scan होते हैं, हर VAE cache process VAE cache directory में `nsfw_classifier_report_rank*.json` report लिखता है। Reports में model thresholds, classifier verdict counts, rejected sample paths, और deletion counts शामिल होते हैं।

Per-backend deletion को `multidatabackend.json` में enabled किया जा सकता है:

```json
{
  "id": "train",
  "type": "local",
  "dataset_type": "image",
  "instance_data_dir": "/data/training/images",
  "delete_nsfw_images": true
}
```

### Filtering Statistics देखना

जब SimpleTuner आपके dataset को process करता है, यह track करता है कि कितनी files filter हुईं और क्यों। ये statistics dataset के cache file (`aspect_ratio_bucket_indices_*.json`) में store होती हैं और WebUI में देखी जा सकती हैं।

Discovery और Parquet के विज़ुअल डेटासेट में बकेट इंडेक्स प्रकाशित ट्रांसफ़ॉर्म रेसिपी भी बताता है। `aspect_ratio_bucket_metadata_<id>.transforms/` में हर रेसिपी की डायरेक्टरी में मापे गए मेटाडेटा की JSON फ़ाइल और बकेट के आस्पेक्ट रेशियो, आकार और क्रॉप निर्देशांकों का SQLite स्टोर होता है। S3 पर इंडेक्स अपडेट करने से पहले फ़ाइलें अपलोड की जाती हैं, ताकि सभी रैंक एक ही रेसिपी खोलें।

पूरी ज्यामिति वाले पुराने JSON कैश में मूल क्रॉप बरकरार रहते हैं। अधूरे कैश के लिए बकेट फिर से बनाए जाते हैं। फ़ोर्स स्कैन और हर एपॉक में दोबारा क्रॉप करने पर नई रेसिपी प्रकाशित होती है और पुराने स्नैपशॉट बने रहते हैं। फ़ाइल-आधारित डेटासेट व्यूअर में क्रॉप संपादित करने से प्रकाशित ट्रांसफ़ॉर्म स्टोर अपडेट होता है।

**Track की जाने वाली Statistics:**
- **total_processed**: Process की गई files की संख्या
- **too_small**: `minimum_image_size` से नीचे होने के कारण filter की गई files
- **too_long**: duration limits से अधिक होने के कारण filter की गई files (audio/video)
- **metadata_missing**: missing metadata के कारण skip की गई files
- **not_found**: जो files locate नहीं हो सकीं
- **already_exists**: cache में पहले से मौजूद files (reprocess नहीं हुईं)
- **nsfw**: VAE cache preprocessing के दौरान NSFW classifier से rejected files
- **other**: अन्य कारणों से filter की गई files

**WebUI में देखना:**

WebUI file browser में datasets browse करते समय, किसी existing dataset वाली directory select करने पर filtering statistics दिखाई देंगी (यदि उपलब्ध हों)। यह diagnose करने में मदद करता है कि आपके dataset में expected से कम usable samples क्यों हैं।

**Filtered files का Troubleshooting:**

यदि बहुत सी files `too_small` के रूप में filter हो रही हैं:
1. अपनी `minimum_image_size` setting check करें — यह `resolution` और `resolution_type` से match होनी चाहिए
2. `resolution_type=pixel` के लिए, `minimum_image_size` minimum shorter edge length है
3. `resolution_type=area` या `pixel_area` के लिए, `minimum_image_size` minimum total area है

अधिक details के लिए नीचे [Troubleshooting](DATALOADER.md#troubleshooting-filtered-datasets) section देखें।

### `slider_strength`

- **Values:** कोई भी float मान (positive, negative, या zero)
- **Description:** dataset को slider LoRA training के लिए चिह्नित करता है, जो contrastive "opposites" सीखकर controllable concept adapters बनाता है।
  - **Positive values** (उदा. `0.5`): "कॉनसेप्ट का अधिक" — brighter eyes, stronger smile, आदि।
  - **Negative values** (उदा. `-0.5`): "कॉनसेप्ट का कम" — dimmer eyes, neutral expression, आदि।
  - **Zero या omitted**: neutral examples जो किसी दिशा में concept push नहीं करते।
- **Note:** जब datasets में `slider_strength` values होती हैं, SimpleTuner batches को fixed cycle में rotate करता है: positive → negative → neutral। हर group के भीतर standard backend probabilities लागू रहती हैं।
- **See also:** slider LoRA training सेटअप के लिए [SLIDER_LORA.md](SLIDER_LORA.md) देखें।

### `vae_cache_clear_each_epoch`

- पहले प्रशिक्षण epoch के बाद हर epoch की शुरुआत में VAE कैश फिर से बनाने के लिए यह विकल्प चालू करें। `crop: true` और `crop_style: random` के साथ, परिवर्तनीय डेटासेट में यादृच्छिक क्रॉप भी दोबारा चुने जाते हैं।
- यह विकल्प बंद होने पर, रैंडम क्रॉपिंग कॉन्फ़िगर होने पर भी प्रशिक्षण हर epoch में उन्हीं क्रॉप और कैश किए गए लेटेंट का इस्तेमाल करता है। दोनों मोड में डेटासेट के रिपीट उसी epoch के कैश किए गए लेटेंट का इस्तेमाल करते हैं।
- निश्चित लक्ष्य आकार वाले और बिना जोड़े गए कंडीशनिंग इनपुट के नेटिव Webshart Parquet छवि डेटासेट तैयार व्यू का दोबारा उपयोग करते हैं। प्रोवाइडर पंक्तियाँ पढ़ते समय नए क्रॉप ऑफ़सेट चुनता है और संबंधित VAE लेटेंट ज़रूरत के अनुसार एन्कोड करता है। अगले epoch की शुरुआत में इस रन के कैश से पिछले epoch के लेटेंट हटा दिए जाते हैं।
- जब किसी परिवर्तनशील स्रोत डेटासेट के क्रॉप बदलते हैं, तो उसके मेटाडेटा की प्रतिलिपि लेने वाले कंडीशनिंग डेटासेट को भी नए क्रॉप निर्देशांक मिलते हैं। उनके कैश किए गए लेटेंट उसी के अनुसार अपडेट होते हैं।

### `vae_cache_ondemand`

- **Values:** `true` | `false`
- **Description:** Dataset पर enable होने पर missing VAE latents startup में precompute होने के बजाय training के दौरान encode होकर उस dataset के VAE cache में लिखे जाते हैं।
- **Note:** Global `--vae_cache_ondemand` अभी भी सभी datasets पर लागू होता है। जब global option false हो और केवल चुने हुए datasets के VAE latents on demand encode करने हों, तब यह dataset option उपयोग करें।

### `disable_validation`

Dataset को training में रखते हुए validation samples के स्रोत से हटाने के लिए `disable_validation: true` सेट करें।

### `compress_cache`

इस dataset की disk cache को compress करने के लिए `compress_cache: true` और compression बंद करने के लिए `false` सेट करें। `--compress_disk_cache` की setting इस्तेमाल करने के लिए key छोड़ दें।

### `vae_cache_disable`

- **Values:** `true` | `false`
- **Description:** किसी dataset पर सक्षम होने पर, वह dataset VAE latents को on demand encode करता है और नए generated latents को disk पर नहीं लिखता। यह बड़े datasets के लिए उपयोगी है जहाँ disk space चिंता का विषय है या लिखना व्यावहारिक नहीं है।
- **Note:** global `--vae_cache_disable` अभी भी सभी datasets पर लागू होता है। जब global option false हो, तब केवल चुने हुए datasets के लिए VAE cache writes disable करने के लिए इस dataset option का उपयोग करें। हटाया गया `disable_vae_cache` spelling reject किया जाता है; `vae_cache_disable` उपयोग करें।

### VAE cache strategy चुनना

`vae_cache_ondemand` startup time कम करने के बदले training के दौरान काम करता है; यह VRAM optimization नहीं है। अपेक्षित cache reuse और training के दौरान VAE को उपलब्ध रख पाने के आधार पर हर dataset के लिए strategy चुनें:

1. **बहुत बड़ा, reusable dataset:** जब पूरा precache pass training को बहुत देर तक रोकेगा, तब `vae_cache_ondemand=true` सेट करें। सभी images का इंतजार किए बिना training शुरू हो जाती है, और हर missing latent cache में लिखा जाता है ताकि बाद की visits में उसका reuse हो सके।
2. **बहुत high-resolution dataset:** जब training model loaded होने के साथ VAE encoding से OOM हो सकता है, तब `vae_cache_ondemand=false` रखें और global option भी false रखें। Default startup precache से training से पहले VAE unload किया जा सकता है। On-demand mode और `vae_cache_disable` दोनों को training के दौरान VAE encoding चाहिए, इसलिए वे इस memory constraint को हल नहीं करते। VAE tiling या slicing startup precache के दौरान peak memory कम कर सकता है।
3. **बहुत कम expected reuse वाला web-scale dataset:** जब dataset में millions या billions images हों और planned run के एक epoch के पास पहुँचने की संभावना न हो, तब `vae_cache_disable=true` सेट करें। Sampled images अब भी on demand encode होती हैं, लेकिन जब ज्यादातर latents दोबारा read नहीं होंगे तब cache writes और storage growth से बचा जाता है। इसकी training-time VAE memory requirement on-demand caching जैसी ही है।

### `skip_file_discovery`

- आप शायद इसे कभी सेट नहीं करना चाहेंगे — यह केवल बहुत बड़े datasets के लिए उपयोगी है।
- यह parameter values की comma या space separated सूची स्वीकार करता है, जैसे `vae metadata aspect text`, ताकि loader configuration के एक या अधिक चरणों के लिए file discovery skip की जा सके।
- यह commandline option `--skip_file_discovery` के बराबर है।
- यह तब उपयोगी है जब आपके पास ऐसे datasets हों जिन्हें trainer को हर startup पर scan करने की आवश्यकता नहीं है, जैसे उनके latents/embeds पहले से पूरी तरह cached हों। इससे startup और training resume तेज़ होते हैं।

### `preserve_data_backend_cache`

- आप शायद इसे कभी सेट नहीं करना चाहेंगे — यह केवल बहुत बड़े AWS datasets के लिए उपयोगी है।
- `skip_file_discovery` की तरह, इसे startup पर अनावश्यक, लंबी, और महँगी filesystem scans रोकने के लिए सेट किया जा सकता है।
- यह boolean मान लेता है, और `true` होने पर generated filesystem list cache file launch पर हटाई नहीं जाती।
- यह बहुत बड़े और धीमे storage systems (जैसे S3 या local SMR spinning hard drives) के लिए उपयोगी है, जिनका response time बहुत धीमा होता है।
- इसके अतिरिक्त, S3 पर backend listing लागत बढ़ा सकती है और इससे बचना चाहिए।

> ⚠️ **दुर्भाग्य से, यदि डेटा सक्रिय रूप से बदल रहा है तो इसे सेट नहीं किया जा सकता।** ट्रेनर pool में जोड़े गए नए डेटा को नहीं देख पाएगा; इसके लिए पूर्ण scan फिर से करना पड़ेगा।

### `hash_filenames`

- VAE cache entries की filenames हमेशा hashed होती हैं। यह user‑configurable नहीं है और लंबे filenames वाले datasets को बिना path length issues के उपयोग करने में मदद करता है। आपके कॉन्फ़िगरेशन में कोई भी `hash_filenames` सेटिंग ignore की जाएगी।

## Grounding (Spatial Annotations)

Grounding pipeline प्रत्येक entity के लिए bounding box और mask annotations सक्षम करता है, जो training के दौरान spatial grounding के लिए उपयोग होते हैं। यह multi-subject fine-tuning में subject bleeding को रोकने के लिए उपयोगी है।

### Grounding सक्षम करना

किसी भी image या video dataset में `grounding` block जोड़ें:

```json
{
  "id": "my-dataset",
  "type": "local",
  "dataset_type": "image",
  "instance_data_dir": "/path/to/images",
  "grounding": {
    "enabled": true
  }
}
```

Grounding pipeline सक्षम करने के लिए `--max_grounding_entities` को 0 से बड़े मान पर सेट करना भी आवश्यक है (उदा. 8)।

### Bounding boxes की स्वचालित पहचान

यदि आपके पास पहले से `.bbox` annotations नहीं हैं, तो आप SimpleTuner को [Florence-2](https://huggingface.co/florence-community/Florence-2-large) का उपयोग करके स्वचालित रूप से उत्पन्न करने दे सकते हैं। `grounding` config के अंदर एक `auto_detect` block जोड़ें:

```json
{
    "id": "my-images",
    "type": "local",
    "dataset_type": "image",
    "instance_data_dir": "/data/images",
    "grounding": {
        "enabled": true,
        "auto_detect": {
            "enabled": true,
            "model": "florence-community/Florence-2-large",
            "labels": ["person", "dog", "cat"],
            "batch_size": 4
        }
    }
}
```

| Key | Default | विवरण |
|-----|---------|-------------|
| `enabled` | `false` | स्वचालित पहचान सक्षम करें। |
| `model` | `florence-community/Florence-2-large` | HuggingFace Florence-2 model ID। |
| `labels` | `[]` | Guided detection के लिए वैकल्पिक entity labels की सूची (`<OPEN_VOCABULARY_DETECTION>` का उपयोग करती है)। खाली होने पर, Florence-2 स्वचालित रूप से प्रत्येक image का caption बनाता है और पाए गए phrases को ground करता है (`<CAPTION>` + `<CAPTION_TO_PHRASE_GROUNDING>` का उपयोग करता है)। |
| `batch_size` | `4` | प्रति inference batch में images की संख्या। |

स्वचालित पहचान dataset setup के दौरान एक बार चलती है। जिन images में पहले से `.bbox` sidecar फ़ाइल है, उन्हें छोड़ दिया जाता है, इसलिए interruption के बाद सुरक्षित रूप से resume किया जा सकता है। Model accelerator device पर load होता है और detection पूरा होने के बाद तुरंत free हो जाता है।

> **नोट:** स्वचालित पहचान केवल `type: "local"` backends को सपोर्ट करती है।

### `.bbox` sidecar फ़ाइलें

प्रत्येक image के साथ उसी base name की `.bbox` फ़ाइल रखें।

`.bbox` फ़ाइल तीन formats सपोर्ट करती है: JSON array, JSON lines, YOLO txt format।

Bounding box coordinates XYXY format में [0, 1] पर normalised होते हैं। YOLO format centre-based XYWH का उपयोग करता है और स्वचालित रूप से convert होता है। `mask` field वैकल्पिक है।

### Parquet / HuggingFace bbox column

Parquet या HuggingFace datasets के लिए, backend config में `bbox_column` specify करें।

## Samples फ़िल्टर करना

### `filter_func`

`filter_func` किसी भी dataset backend के top level पर सेट किया जा सकता है ताकि metadata buckets और VAE caches बनने से पहले samples skip किए जा सकें। Hugging Face backends compatibility के लिए पुराने `huggingface.filter_func` स्थान को अभी भी स्वीकार करते हैं, लेकिन दोनों मौजूद होने पर top-level value प्राथमिकता लेती है।

Supported filters:

- `collection`: row के `collection` field के लिए exact-match whitelist।
- `quality_thresholds`: `quality_column` (default: `quality_assessment`) में minimum numeric values।
- `min_width` / `min_height`: width और height fields उपलब्ध होने पर minimum row dimensions।
- `path_include` / `path_exclude`: local, AWS, CSV, Hugging Face, parquet, और Webshart datasets के लिए filename/path filtering। `path_include` whitelist है और `path_exclude` blacklist है। दोनों match होने पर exclude जीतेगा।
- `path_match`: path matching mode. Flat keys के लिए default `auto` है: plain text के लिए substring match, `*` और `?` के लिए glob, और `re:` prefix वाले patterns के लिए regex। `contains`, `glob`, `regex`, या `exact` भी इस्तेमाल कर सकते हैं।

```json
{
  "filter_func": {
    "path_include": ["clothing", "notable", "*/curated/*.jpg"],
    "path_exclude": ["watermark", "bad"],
    "path_match": "auto"
  }
}
```

पुराना nested form `filter_func.path.include` / `exclude` / `mode` existing configs के लिए अब भी accepted है, लेकिन नए configs में ऊपर वाली flat keys इस्तेमाल करें।

## Captions फ़िल्टर करना

### `caption_filter_list`

- **केवल text embed datasets के लिए।** यह एक JSON सूची, txt फ़ाइल का path, या JSON document का path हो सकता है। Filter strings simple terms हो सकते हैं जिन्हें सभी captions से हटाया जाए, या वे regular expressions हो सकते हैं। इसके अतिरिक्त, sed‑style `s/search/replace/` entries captions में strings को हटाने की बजाय _replace_ करने के लिए उपयोग की जा सकती हैं।

टेक्स्ट एम्बेडिंग कैश खुलने पर फ़िल्टर फ़ाइलें पढ़ी जाती हैं। फ़िल्टर की गई कैश कुंजियाँ एन्कोडर को भेजे गए टेक्स्ट पर आधारित होती हैं। अपग्रेड करने के बाद, कैप्शन फ़िल्टर वाले कैश के एम्बेडिंग फिर से बनाएँ। अगर आप किसी पुराने रिलीज़ में बनाए गए कैश के फ़िल्टर बंद करते हैं, तो उस कैश को भी फिर से बनाएँ।

#### Example filter list

पूरा उदाहरण [यहाँ](/config/caption_filter_list.txt.example) उपलब्ध है। इसमें BLIP (all common variety), LLaVA, और CogVLM द्वारा लौटाई गई सामान्य repetitive और negative strings होती हैं।

यह एक छोटा उदाहरण है, जिसे नीचे समझाया गया है:

```
arafed
this .* has a
^this is the beginning of the string
s/this/will be found and replaced/
```

क्रम से, ये लाइनों का व्यवहार:

- `arafed ` (आख़िर में space के साथ) उस caption से हटाया जाएगा जहाँ यह मिलता है। अंत में space रखने से caption बेहतर दिखेगा क्योंकि double‑spaces नहीं बचेंगे। यह आवश्यक नहीं है, लेकिन अच्छा दिखता है।
- `this .* has a` एक regular expression है जो "this ... has a" वाले किसी भी भाग को हटाएगा; `.*` का मतलब है "जो भी मिले" जब तक कि "has a" न मिल जाए।
- `^this is the beginning of the string` phrase को हटाएगा, लेकिन केवल तब जब यह caption की शुरुआत में हो।
- `s/this/will be found and replaced/` caption में "this" के पहले instance को "will be found and replaced" से बदल देगा।

> ❗Regular expressions को debug और test करने के लिए [regex 101](https://regex101.com) का उपयोग करें।

# Advanced techniques

## Advanced Example Configuration

```json
[
  {
    "id": "something-special-to-remember-by",
    "type": "local",
    "instance_data_dir": "/path/to/data/tree",
    "crop": false,
    "crop_style": "random|center|corner|face",
    "crop_aspect": "square|preserve|closest|random",
    "crop_aspect_buckets": [0.33, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75],
    "resolution": 1.0,
    "resolution_type": "area|pixel",
    "minimum_image_size": 1.0,
    "prepend_instance_prompt": false,
    "instance_prompt": "something to label every image",
    "only_instance_prompt": false,
    "caption_strategy": "filename|instanceprompt|parquet|textfile|webshart",
    "disable_multiline_split": false,
    "cache_dir_vae": "/path/to/vaecache",
    "vae_cache_clear_each_epoch": true,
    "probability": 1.0,
    "repeats": 0,
    "start_epoch": 1,
    "start_step": 0,
    "text_embeds": "alt-embed-cache",
    "image_embeds": "vae-embeds-example",
    "conditioning_image_embeds": "conditioning-embeds-example"
  },
  {
    "id": "another-special-name-for-another-backend",
    "type": "aws",
    "aws_bucket_name": "something-yummy",
    "aws_region_name": null,
    "aws_endpoint_url": "https://foo.bar/",
    "aws_access_key_id": "wpz-764e9734523434",
    "aws_secret_access_key": "xyz-sdajkhfhakhfjd",
    "aws_data_prefix": "",
    "cache_dir_vae": "s3prefix/for/vaecache",
    "vae_cache_clear_each_epoch": true,
    "repeats": 0
  },
  {
      "id": "vae-embeds-example",
      "type": "local",
      "dataset_type": "image_embeds",
      "disabled": false
  },
  {
      "id": "conditioning-embeds-example",
      "type": "local",
      "dataset_type": "conditioning_image_embeds",
      "disabled": false
  },
  {
    "id": "an example backend for text embeds.",
    "dataset_type": "text_embeds",
    "default": true,
    "type": "aws",
    "aws_bucket_name": "textembeds-something-yummy",
    "aws_region_name": null,
    "aws_endpoint_url": "https://foo.bar/",
    "aws_access_key_id": "wpz-764e9734523434",
    "aws_secret_access_key": "xyz-sdajkhfhakhfjd",
    "aws_data_prefix": "",
    "cache_dir": ""
  },
  {
    "id": "alt-embed-cache",
    "dataset_type": "text_embeds",
    "default": false,
    "type": "local",
    "cache_dir": "/path/to/textembed_cache"
  }
]
```

## CSV URL list से सीधे training

**Note: आपके CSV में आपकी images के captions शामिल होने चाहिए।**

> ⚠️ यह advanced **और** experimental फीचर है, और इसमें समस्याएँ आ सकती हैं। यदि ऐसा हो, तो कृपया [issue](https://github.com/bghira/simpletuner/issues) खोलें!

डेटा को URL list से मैन्युअल डाउनलोड करने के बजाय, आप इसे सीधे trainer में plug कर सकते हैं।

**Note:** image data को मैन्युअल डाउनलोड करना हमेशा बेहतर होता है। local disk space बचाने का एक और तरीका [cloud storage के साथ local encoder caches](#local-cache-with-cloud-dataset) उपयोग करना हो सकता है।

### Advantages

- डेटा सीधे डाउनलोड करने की जरूरत नहीं
- SimpleTuner के caption toolkit से URL list को सीधे caption किया जा सकता है
- disk space बचता है, क्योंकि केवल image embeds (यदि लागू हों) और text embeds स्टोर होते हैं

### Disadvantages

- हर image डाउनलोड कर उसके metadata collect करने के लिए महँगा और संभावित रूप से धीमा aspect bucket scan चाहिए
- डाउनलोड की गई images on‑disk cached होती हैं, जो बहुत बड़ी हो सकती हैं। यह सुधार का क्षेत्र है क्योंकि इस संस्करण में cache management बहुत बेसिक है, write‑only/delete‑never
- यदि dataset में invalid URLs बहुत हैं, तो resume के समय भी समय बर्बाद हो सकता है क्योंकि अभी bad samples **कभी** URL list से हटाए नहीं जाते
  - **Suggestion:** पहले URL validation task चलाएँ और bad samples हटाएँ।

### Configuration

आवश्यक keys:

- `type: "csv"`
- `csv_caption_column`
- `csv_cache_dir`
- `caption_strategy: "csv"`

इमेज के URL या स्थानीय फ़ाइल पथ वाले कॉलम का नाम JSON में `csv_url_column` में दें। CSV ब्लूप्रिंट में इसका नाम **asset column** है। डिफ़ॉल्ट `url` है। उदाहरण में CSV का हेडर `image_url` है।

```json
[
    {
        "id": "csvtest",
        "type": "csv",
        "csv_caption_column": "caption",
        "csv_url_column": "image_url",
        "csv_file": "/Volumes/ml/dataset/test_list.csv",
        "csv_cache_dir": "/Volumes/ml/cache/csv/test",
        "cache_dir_vae": "/Volumes/ml/cache/vae/sdxl",
        "caption_strategy": "csv",
        "image_embeds": "image-embeds",
        "crop": true,
        "crop_aspect": "square",
        "crop_style": "center",
        "resolution": 1024,
        "maximum_image_size": 1024,
        "target_downsample_size": 1024,
        "resolution_type": "pixel",
        "minimum_image_size": 0,
        "disabled": false,
        "skip_file_discovery": "",
        "preserve_data_backend_cache": false
    },
    {
      "id": "image-embeds",
      "type": "local"
    },
    {
        "id": "text-embeds",
        "type": "local",
        "dataset_type": "text_embeds",
        "default": true,
        "cache_dir": "/Volumes/ml/cache/text/sdxl",
        "disabled": false,
        "preserve_data_backend_cache": false,
        "skip_file_discovery": "",
        "write_batch_size": 128
    }
]
```

## Parquet caption strategy / JSON Lines datasets { #parquet-caption-strategy-json-lines-datasets }

> ⚠️ यह advanced फीचर है और अधिकांश users के लिए आवश्यक नहीं होगा।

जब आप सैकड़ों हजारों या लाखों images वाले बहुत बड़े dataset पर मॉडल train करते हैं, तो metadata को txt files की बजाय parquet database में स्टोर करना सबसे तेज़ होता है — खासकर जब training data S3 bucket पर हो।

Parquet caption strategy आपको अपनी सभी files को उनके `id` मान के आधार पर नाम देने देता है, और captions को config मान के जरिए बदलने देता है, बजाय कई text files अपडेट करने या captions बदलने के लिए files rename करने के।

यहाँ [photo-concept-bucket](https://huggingface.co/datasets/bghira/photo-concept-bucket) dataset के captions और data का उपयोग करने वाला एक उदाहरण dataloader कॉन्फ़िगरेशन है:

```json
{
  "id": "photo-concept-bucket",
  "type": "local",
  "instance_data_dir": "/models/training/datasets/photo-concept-bucket-downloads",
  "caption_strategy": "parquet",
  "metadata_backend": "parquet",
  "parquet": {
    "path": "photo-concept-bucket.parquet",
    "filename_column": "id",
    "caption_column": "cogvlm_caption",
    "fallback_caption_column": "tags",
    "width_column": "width",
    "height_column": "height",
    "identifier_includes_extension": false
  },
  "resolution": 1.0,
  "minimum_image_size": 0.75,
  "maximum_image_size": 2.0,
  "target_downsample_size": 1.5,
  "prepend_instance_prompt": false,
  "instance_prompt": null,
  "only_instance_prompt": false,
  "disable": false,
  "cache_dir_vae": "/models/training/vae_cache/photo-concept-bucket",
  "probability": 1.0,
  "skip_file_discovery": "",
  "preserve_data_backend_cache": false,
  "vae_cache_clear_each_epoch": true,
  "repeats": 1,
  "crop": true,
  "crop_aspect": "closest",
  "crop_style": "random",
  "crop_aspect_buckets": [1.0, 0.75, 1.23],
  "resolution_type": "area"
}
```

इस कॉन्फ़िगरेशन में:

- `caption_strategy` को `parquet` पर सेट किया गया है।
- `metadata_backend` को `parquet` पर सेट किया गया है।
- एक नया सेक्शन `parquet` परिभाषित किया जाना चाहिए:
  - `path` parquet या JSONL फ़ाइल का path है।
  - `filename_column` table में filenames रखने वाले column का नाम है। यहाँ हम numeric `id` column का उपयोग कर रहे हैं (अनुशंसित)।
  - `caption_column` captions रखने वाले column का नाम है। यहाँ `cogvlm_caption` column का उपयोग किया गया है। LAION datasets में यह TEXT field होगा।
  - `width_column` और `height_column` strings, int, या single‑entry Series जैसे प्रकार वाले columns हो सकते हैं, जो image के वास्तविक dimensions बताते हैं। इससे dataset preparation time बेहतर होता है क्योंकि हमें dimensions खोजने के लिए वास्तविक images access नहीं करनी पड़तीं।
  - `fallback_caption_column` एक वैकल्पिक column नाम है जिसमें fallback captions होते हैं। ये primary caption field खाली होने पर उपयोग होते हैं। यहाँ `tags` column उपयोग किया गया है।
  - Null, NaN और खाली caption मानों को अनुपलब्ध माना जाता है। सूचियों में उपयोगी captions बने रहते हैं। कॉन्फ़िगर किया गया fallback लगाने के बाद भी जिस पंक्ति में कोई उपयोगी caption नहीं होता, उसे छोड़ दिया जाता है। Manifest में कम से कम एक उपयोगी caption होना चाहिए।
  - `identifier_includes_extension` को `true` सेट करें जब filename column में image extension शामिल हो। अन्यथा extension `.png` मान लिया जाएगा। Table के filename column में extensions शामिल करना अनुशंसित है।

> ⚠️ Parquet support capability केवल captions पढ़ने तक सीमित है। आपको अपनी image samples के लिए अलग से data source populate करना होगा, जहाँ filenames "{id}.png" हों। ideas के लिए [scripts/datasets](/scripts/datasets) डायरेक्टरी के scripts देखें।

अन्य dataloader कॉन्फ़िगरेशन की तरह:

- `prepend_instance_prompt` और `instance_prompt` सामान्य रूप से व्यवहार करते हैं।
- प्रशिक्षण runs के बीच किसी sample के caption को अपडेट करने पर नया embed cache होगा, लेकिन पुराना (orphaned) unit हटेगा नहीं।
- जब किसी dataset में image मौजूद नहीं है, तो उसका filename caption के रूप में उपयोग होगा और error emit होगा।

## Cloud dataset के साथ local cache { #local-cache-with-cloud-dataset }

महंगे local NVMe storage का अधिकतम उपयोग करने के लिए, आप image files (png, jpg) को S3 bucket पर रख सकते हैं, और local storage को text encoder(s) और VAE (यदि लागू हों) से निकाले गए feature maps cache करने के लिए उपयोग कर सकते हैं।

इस उदाहरण कॉन्फ़िगरेशन में:

- Image data S3‑compatible bucket पर स्टोर होता है
- VAE data /local/path/to/cache/vae पर स्टोर होता है
- Text embeds /local/path/to/cache/textencoder पर स्टोर होते हैं

> ⚠️ `resolution` और `crop` जैसे अन्य dataset options कॉन्फ़िगर करना न भूलें

```json
[
    {
        "id": "data",
        "type": "aws",
        "aws_bucket_name": "text-vae-embeds",
        "aws_endpoint_url": "https://storage.provider.example",
        "aws_access_key_id": "exampleAccessKey",
        "aws_secret_access_key": "exampleSecretKey",
        "aws_region_name": null,
        "cache_dir_vae": "/local/path/to/cache/vae/",
        "caption_strategy": "parquet",
        "metadata_backend": "parquet",
        "parquet": {
            "path": "train.parquet",
            "caption_column": "caption",
            "filename_column": "filename",
            "width_column": "width",
            "height_column": "height",
            "identifier_includes_extension": true
        },
        "preserve_data_backend_cache": false,
        "image_embeds": "vae-embed-storage"
    },
    {
        "id": "vae-embed-storage",
        "type": "local",
        "dataset_type": "image_embeds"
    },
    {
        "id": "text-embed-storage",
        "type": "local",
        "dataset_type": "text_embeds",
        "default": true,
        "cache_dir": "/local/path/to/cache/textencoder/",
        "write_batch_size": 128
    }
]
```

**Note:** `image_embeds` dataset में data paths सेट करने के विकल्प नहीं होते। ये image backend पर `cache_dir_vae` के जरिए कॉन्फ़िगर किए जाते हैं।

### Hugging Face Datasets Support { #hugging-face-datasets-support }

अगर Hub पर column नाम अलग हैं, तो video dataset के लिए `video_column` या audio dataset के लिए `audio_column` सेट करें। इनके default क्रमशः `video` और `audio` हैं। ये keys `huggingface` object में भी मान्य हैं।

SimpleTuner अब Hugging Face Hub से सीधे datasets लोड करना सपोर्ट करता है, बिना पूरे dataset को local डाउनलोड किए। यह experimental फीचर निम्न के लिए आदर्श है:

- Hugging Face पर होस्ट किए गए बड़े datasets
- built‑in metadata और quality assessments वाले datasets
- local storage आवश्यकताओं के बिना तेज़ experimentation

इस फीचर पर विस्तृत दस्तावेज़ के लिए [यह दस्तावेज़](HUGGINGFACE_DATASETS.md) देखें।

Hugging Face dataset का उपयोग करने का एक बेसिक उदाहरण: अपने dataloader configuration में `"type": "huggingface"` सेट करें:

```json
{
  "id": "my-hf-dataset",
  "type": "huggingface",
  "dataset_name": "username/dataset-name",
  "dataset_config": "english",
  "split": "train",
  "caption_strategy": "huggingface",
  "metadata_backend": "huggingface",
  "caption_column": "caption",
  "image_column": "image"
}
```

Hub रिपॉज़िटरी का नामित सबसेट चुनने के लिए **Config** (`dataset_config`) सेट करें। उदाहरण में `dataset_name` वाली रिपॉज़िटरी में `english` सबसेट होना चाहिए। `split` उस सबसेट का डेटा विभाजन चुनता है और `revision` रिपॉज़िटरी की शाखा, टैग या कमिट चुनता है। रिपॉज़िटरी की डिफ़ॉल्ट कॉन्फ़िगरेशन के लिए `dataset_config` छोड़ दें।

### Webshart Datasets

WebUI में डेटासेट खोलें और **Find a setting** में लेबल या JSON कुंजी दर्ज करें। **Source & format** में स्रोत, प्रारूप और वैकल्पिक सबफ़ोल्डर `webshart.subfolder` चुनें। **Cache & downloads** में `webshart.parallel_downloads`, शार्ड कैश की सीमा और Tar के लिए `webshart.buffer_size` तथा `webshart.max_file_size` (बाइट में) मिलते हैं। सीमा शून्य रखने पर फ़ाइल के केवल आवश्यक हिस्से पढ़े जाते हैं। डिफ़ॉल्ट मान के लिए फ़ील्ड खाली करें। Tar कैप्शन का अनुकूलन **Captions & mapping** में है।

कैप्शन खोज के लिए SimpleTuner में पूरे डेटासेट का कैप्शन मैप रखने के बजाय Webshart के शार्ड मेटाडेटा कैश का उपयोग होता है। SimpleTuner की पुरानी कैप्शन JSON फ़ाइलें डिस्क पर रहती हैं, लेकिन पढ़ी नहीं जातीं। Webshart के मूल कैप्शन का उपयोग करने वाले प्रशिक्षण रन के चेकपॉइंट मेटाडेटा में अनुमानित ट्रिगर-शब्द आँकड़े शामिल नहीं होते।

नेटिव सैंपलिंग नीति में VAE की तैयारी स्वीकृत व्यू को समान आकार वाले सीमित बैच में पढ़ती है। काम का बँटवारा प्रशिक्षण क्रम से स्वतंत्र है। पुराने VAE कैश का रखरखाव बाकी काम को शार्ड के अनुसार समूहित करता है।

नेटिव Parquet में तैयार सदस्यता इंडेक्स स्वीकृत सैंपल संदर्भ, गिनती और स्रोत के निश्चित संस्करण रखता है। समर्थित क्रॉप नीतियों वाली इमेज की दोबारा इस्तेमाल होने वाली ज्यामिति `webshart.cache_dir` के अंदर Webshart के प्रति-शार्ड ट्रांसफ़ॉर्म कैश में रहती है। इमेज बाइट्स स्रोत या पूरे शार्ड के अलग कैश से पढ़े जाते हैं। नया स्कैन सफल होने पर नया तैयार संस्करण प्रकाशित होता है। शार्ड की सामग्री बदलने पर उसके बहिष्करण अमान्य हो जाते हैं। स्रोत कैटलॉग का फ़िंगरप्रिंट बदलने पर डेटासेट फिर से खोलें।

SimpleTuner में Webshart ट्रांसफ़ॉर्म कैश की स्वचालित निकासी बंद रहती है। `.webshart-transforms` डायरेक्टरी में केवल ज्यामिति संग्रहीत होती है। सफल फ़ोर्स्ड रीस्कैन कैश की नई पीढ़ी शुरू करता है, इसलिए बार-बार स्कैन करने पर पुरानी पीढ़ियाँ डिस्क पर रह सकती हैं। जिन डेटासेट में हर एपॉक पर दोबारा क्रॉप हो सकता है, उनमें प्रदाता तैयार आकार का पुनः उपयोग करता है और सैंपल पढ़ते समय नया क्रॉप निकालता है।

प्रशिक्षण के दौरान मौजूदा बैच को एम्बेडिंग फ़ाइलें इस्तेमाल किए बिना एन्कोड करने के लिए संबंधित टेक्स्ट एम्बेडिंग प्रविष्टि में `text_cache_encode_only: true` सेट करें। पहले से एम्बेडिंग तैयार करने के लिए लिखने योग्य अलग Local या AWS स्टोर चुनें और इमेज डेटासेट के `text_embeds` में उसका नाम दें।

कैप्शन स्ट्रिंग, मूल JSON ऑब्जेक्ट या दोनों की मिश्रित सूची हो सकते हैं। ऑब्जेक्ट मेटाडेटा और
कैप्शन कैश में पूरे बने रहते हैं; टेक्स्ट एन्कोडर का इनपुट तैयार करते समय हर ऑब्जेक्ट को एक
JSON टेक्स्ट प्रॉम्प्ट में बदला जाता है। उसके फ़ील्ड अलग-अलग कैप्शन विकल्प नहीं बनते।
विकल्पों के लिए सूची और किसी फ़ील्ड को चुनने के लिए `webshart.caption_key` इस्तेमाल करें।
इसके लिए मूल JSON कैप्शन समर्थित webshart बिल्ड चाहिए; यह Ideogram के संरचित कैप्शन
कैनोनिकलाइज़र के साथ भी काम करता है।

Webshart datasets `webshart` package के जरिए WebDataset-style tar shards लोड करते हैं। यह backend aspect bucketing के लिए logical sample metadata उपयोग करता है, इसलिए paired JSON sidecars trainable samples नहीं माने जाते।

```json
{
  "id": "cc12m-webshart",
  "type": "webshart",
  "dataset_type": "image",
  "source": "laion/conceptual-captions-12m-webdataset",
  "metadata": "webshart/conceptual-captions-12m-webdataset-metadata",
  "caption_strategy": "webshart",
  "metadata_backend": "webshart",
  "webshart": {
    "cache_dir": "cache/webshart/cc12m-webshart",
    "shard_cache_gb": 25,
    "parallel_downloads": 4
  }
}
```

- `source` required है और Webshart-discoverable dataset source को point करता है।
- `metadata` optional है और captions वाले separate metadata location को point कर सकता है। `webshart/conceptual-captions-12m-webdataset-metadata` जैसे Hugging Face metadata repos के लिए repo id दें; Webshart source shard के `data/` जैसे subfolder layout को follow करता है।
- इंडेक्स वाले TAR के लिए `metadata` में स्थानीय कैटलॉग JSON फ़ाइल या `hf://datasets/org/catalogues@<commit>/catalogue.json` जैसे पिन किए गए URI का उपयोग करें। ट्रेनिंग, शार्ड प्रीव्यू और कनेक्शन जाँच कैटलॉग में प्रकाशित स्रोत और इंडेक्स रिविज़न का उपयोग करते हैं। इसके लिए TAR कैटलॉग का समर्थन करने वाला Webshart आवश्यक है।
- `metadata_backend` को `webshart` होना चाहिए; `caption_strategy` `webshart` या `instanceprompt` हो सकता है।
- `webshart.cache_dir` SimpleTuner metadata और Webshart caches store करता है। `shard_cache_gb` और `parallel_downloads` Webshart shard cache को pass किए जाते हैं; whole-shard caching disable करने और indexed range reads बनाए रखने के लिए `shard_cache_gb` को `0` सेट करें।
- Hub पर Parquet के लिए स्रोत कमिट को `webshart.revision` और मेटाडेटा इंडेक्स के कमिट को `webshart.metadata_revision` में सेट करें। दोनों में पूरा 40-अक्षर वाला SHA दें। अगर इंडेक्स स्रोत का कमिट तय करता है, तो स्रोत रिविज़न खाली छोड़ें या वही कमिट दें।
- Hub के Parquet शार्ड में चित्र सपाट बाइनरी कॉलम में हों तो `webshart.repacked_cache_gb` से अतिरिक्त डिस्क सीमा GiB में तय करें। Webshart छोटे पेज वाली प्रतियों की जाँच करके उन्हें शार्ड कैश की `.repacked` डायरेक्टरी में रखता है। डिफ़ॉल्ट 0 (बंद) है। स्रोत शार्ड कैश चालू करें और इस सुविधा वाला Webshart तथा PyArrow इंस्टॉल करें। कैश में डेटा न होने पर मूल Hub रिविज़न से पढ़ा जा सकता है।
- आस्पेक्ट बकेट का क्रमिक प्रीफ़ेच सैंपलर के क्रम में मौजूदा विंडो और डिफ़ॉल्ट रूप से एक अगली विंडो को पढ़ता है। यह `shard_cache_gb` की डिस्क सीमा का पालन करता है। हर साझा कैश का एक वर्कर एक साथ अधिकतम `parallel_downloads` डाउनलोड करता है। प्रशिक्षण फिर शुरू करने पर यह सहेजी गई विंडो से चलता है और इस्तेमाल हो चुके शार्ड को कैश से हटाने देता है। प्रशिक्षण फिर शुरू करते समय पृष्ठभूमि में एक साथ चलने वाले डाउनलोड की संख्या अलग से तय करने के लिए `SIMPLETUNER_WEBSHART_PREFILL_DOWNLOADS` सेट करें। डिस्क कैश की क्षमता से अलग प्रीफ़ेच की सीमा तय करने के लिए `SIMPLETUNER_WEBSHART_PREFILL_GIB` सेट करें (इसके लिए `sequential_prefill(max_bytes=...)` का समर्थन करने वाला Webshart चाहिए)। मौजूदा विंडो डिस्क कैश में समाती है तो उसे प्रीफ़ेच किया जाता है। `0` पर केवल मौजूदा विंडो प्रीफ़ेच होती है।
- प्रशिक्षण फिर शुरू करते समय आप Webshart की कैश डायरेक्टरी, डिस्क की सीमा, `parallel_downloads` और `buffer_size` बदल सकते हैं। तैयार डेटासेट का कैश स्थानांतरित करने पर मूल सैंपल इंडेक्स और छवियों की ज्यामिति की जानकारी नए स्थान पर उपलब्ध रखें। यदि पुराने चेकपॉइंट के सैंपलर फ़िंगरप्रिंट में कैश सेटिंग्स शामिल हैं, तो पहले मूल सेटिंग्स के साथ प्रशिक्षण फिर शुरू करें और नया चेकपॉइंट सहेजें। उसके बाद सेटिंग्स बदलें।
- किसी वर्कर पर अलग-अलग Webshart डेटासेट की डिस्क क्षमता बदलने के लिए `SIMPLETUNER_WEBSHART_SHARD_CACHE_GIB` को `{"photos": 96}` जैसे JSON ऑब्जेक्ट पर सेट करें। हर डेटासेट ID के लिए मान GiB में एक धनात्मक सीमा है। यह परिवर्तन वर्कर शुरू होने पर लागू होता है और डेटासेट कॉन्फ़िगरेशन तथा सैंपलर चेकपॉइंट को सुरक्षित रखता है।
- DEBUG लॉग स्तर पर नेटिव बैच के लिए आस्पेक्ट बकेट, फ़िज़िकल शार्ड की संख्या और बैच चुनने, इमेज पढ़ने, रिकॉर्ड बनाने तथा कंडीशनिंग इनपुट तैयार करने का समय दिखता है। आस्पेक्ट प्रीफ़ेच चालू होने पर ज़रूरी शार्ड की लीज़ लेने का समय चयन में शामिल रहता है और अलग से भी दिखता है। इसमें स्थानीय कैश का समय शामिल हो सकता है।
- `webshart.metadata_cache_dir` में shard catalogue और capture manifest index रहते हैं। डिफ़ॉल्ट पथ `webshart.cache_dir` के भीतर `metadata_cache` है।
- `webshart.shard_cache_dir` में डाउनलोड किए गए shards रहते हैं। डिफ़ॉल्ट पथ `webshart.cache_dir` के भीतर `shard_cache` है।
- हर प्रशिक्षण प्रक्रिया के लिए अलग डायरेक्टरी बनाने के लिए कैश पथ में `{global_rank}` का उपयोग करें (एकल प्रक्रिया में रैंक `0` है)। तैयार मेटाडेटा साझा रखने के लिए केवल `webshart.shard_cache_dir` को `{env:CACHE_ROOT}/shards_{global_rank}` जैसे पथ पर सेट करें। हर शार्ड डायरेक्टरी पर `shard_cache_gb` की सीमा अलग से लागू होती है।
- एक ही क्रम में शार्ड पढ़ने वाले रैंकों की हर जोड़ी के लिए डिस्क कैश साझा करने हेतु `webshart.shard_cache_dir` को `cache/shards/{rank_group:2}` पर सेट करें। ग्लोबल रैंक 0–1 डायरेक्टरी `0` और रैंक 2–3 डायरेक्टरी `1` का उपयोग करते हैं। समूह का आकार बदलने के लिए 2 की जगह वांछित संख्या दें। जब हर रैंक शार्ड को स्वतंत्र रूप से शफ़ल करती है, तब हर रैंक की अपनी सबडायरेक्टरी रहती है।
- रिमोट Parquet के लिए पूरे शार्ड का कैश चालू होने पर हर बैकएंड दो रीड के बीच कैश किए गए शार्ड का एक रीडर खुला रखता है। एक साथ चल रहे डाउनलोड और सक्रिय रीडर द्वारा लॉक किए गए शार्ड के लिए `shard_cache_gb` से अधिक डिस्क स्थान रखें। Webshart पुराने शार्ड हटाने से पहले हर डाउनलोड को एक अस्थायी फ़ाइल में लिखता है।
- हर तैयार आस्पेक्ट बकेट के सैंपल मिलाने के लिए `webshart.sampling_policy=global` रखें। स्टोरेज में पास-पास के सैंपल से बैच बनाने के लिए `shard_local` चुनें। इससे DataComp जैसे रिमोट डेटासेट के कैश में शार्ड कम बार बदलते हैं। मौजूदा सैंपलर रखने के लिए यह विकल्प छोड़ दें।
- हर डेटा रैंक के लिए अलग शार्ड कर्सर चुनने के लिए `webshart.sampling_policy=rank_shard_local` सेट करें। रैंक r को r, r + डेटा रैंकों की संख्या और इसी क्रम के शार्ड मिलते हैं। हर स्थानीय बैच के बाद अगला तैयार आस्पेक्ट बकेट चुना जाता है। अधूरे बकेट उसी रैंक के अगले शार्ड में पूरे होते हैं। शफ़ल सीड केवल आवंटित शार्ड का क्रम बदलता है। जिस रैंक के बैच पहले ख़त्म होते हैं, वही वितरित एपॉक की सीमा तय करता है। नीति को नए डेटासेट एपॉक की शुरुआत में बदलें।
- TAR और Parquet के शार्ड-लोकल सैंपलिंग में `webshart.sampling_order` का डिफ़ॉल्ट `sequential` है। `shuffled` विंडो और हर आस्पेक्ट बकेट की पंक्तियों का क्रम बदलता है। अधूरे बैच की पंक्तियाँ अगली विंडो में जाती हैं। पैडिंग नीति एपॉक के अंत में लागू होती है। चेकपॉइंट में लंबित पंक्तियों के संदर्भ भी सहेजे जाते हैं। पुराने चेकपॉइंट को मूल कॉन्फ़िगरेशन से फिर शुरू करें।
- डेटासेट के शीर्ष-स्तरीय `filter_func` में एक या दोनों सीमाएँ तय करें, जैसे `"filter_func": {"max_white_fraction": 0.98, "max_black_fraction": 0.95}`। बकेट बनाते समय Webshart इंडेक्स से `white_fraction` और `black_fraction` पढ़ता है। इनके मान 0 से 1 के बीच होते हैं। छवि तभी शामिल होती है जब हर निर्धारित सीमा के लिए मान मौजूद हो और उस सीमा से कम या उसके बराबर हो। कोई मान गायब या अमान्य होने पर छवि तभी छोड़ी जाती है जब उसकी सीमा तय की गई हो। बिना स्कैन की गई छवियाँ शामिल करने के लिए दोनों सीमाएँ छोड़ दें।
- Webshart Parquet में `filter_func` के अंतर्गत `caption_exclude_substrings` और `max_p_watermark` भी उपलब्ध हैं। पहला विकल्प किसी भी कैप्शन में सूचीबद्ध वाक्यांश मिलने पर पंक्ति को हटा देता है और बड़े तथा छोटे अक्षरों में भेद नहीं करता। दूसरा केवल संख्यात्मक `p_watermark` कॉलम वाले स्रोतों पर लगाएँ। अनुपलब्ध या अमान्य स्कोर वाली पंक्तियाँ हट जाती हैं। टेक्स्ट कैश तैयार करते समय या ऑनलाइन प्रशिक्षण में प्रत्येक शार्ड विंडो खोलते समय फ़िल्टर लागू होता है। `"filter_func": {"caption_exclude_substrings": ["watermark", "stock photo"]}`
- `shard_local` में `webshart.shuffle_seed` से हर रैंक अपने क्रम में शार्ड पढ़ती है और हर बकेट में अलग पंक्तियाँ लेती है। किसी शार्ड में रैंक की संख्या से कम पंक्तियों वाले बकेट छोड़ दिए जाते हैं। प्रीफ़ेच हर रैंक की कैश उपनिर्देशिका में उसी क्रम का उपयोग करता है।
- `webshart.window_shards` तय करता है कि आस्पेक्ट रेशियो के अनुसार बकेट बनाने के लिए एक विंडो में कितने लगातार शार्ड लिए जाएँ। `shard_local` का डिफ़ॉल्ट 4 है। बड़ी विंडो से अधिक बकेट भर सकते हैं, लेकिन शुरुआत में अधिक मेटाडेटा पढ़ना पड़ता है। `rank_shard_local` या स्पष्ट रूप से सेट किए गए `webshart.shuffle_seed` के साथ चौड़ाई 1 होनी चाहिए। प्रशिक्षण फिर शुरू करते समय वही चौड़ाई रखें।
- `webshart.transform_cache_gb` Parquet ट्रांसफ़ॉर्म कैश की सीमा GiB में तय करता है। धनात्मक मान देने पर पुरानी प्रविष्टियाँ हटती हैं और ज़रूरत पर फिर से गणना होती है। इसे छोड़ने पर कोई सीमा नहीं होती।
- `webshart.materialize_index` सक्रिय करने पर प्रशिक्षण से पहले सदस्यता और ज्यामिति का पूरा इंडेक्स बनता है। डिफ़ॉल्ट मान false है, जिससे संभव होने पर विंडो के अनुसार तैयारी होती है।
- वर्कर का डिस्क पूर्वावलोकन कैटलॉग, हर रैंक के बैच आकार और बकेट संख्या से नए रन के लिए कम डिस्क उपयोग और पूरे इंडेक्स की सेटिंग सुझाता है। पूरे इंडेक्स के लिए सभी मीडिया शार्ड सहेजना ज़रूरी नहीं है। प्रशिक्षण फिर शुरू करते समय मूल सैंपलिंग नीति और विंडो बनाए रखें।
- पहले से तैयार इंडेक्स के बिना TAR और Parquet इमेज डेटासेट हर शार्ड विंडो खुलने पर आस्पेक्ट बकेट बना सकते हैं। `shard_local` या `rank_shard_local`, डेटासेट मिक्सिंग के लिए `uniform` या `round-robin`, और टेक्स्ट व लेटेंट की ऑन-डिमांड एन्कोडिंग इस्तेमाल करें। पिक्सेल-स्पेस मॉडल को लेटेंट की ज़रूरत नहीं होती। अधूरे बकेट अगली विंडो तक रखे जाते हैं। ऑटोमैटिक वेटिंग, ऑफ़लाइन कैश तैयारी और डेटासेट-आधारित वैलिडेशन के लिए इंडेक्स चाहिए।
- Parquet एडिट डेटासेट लक्ष्य वाली भौतिक पंक्ति से एक `reference_strict` कंडीशनिंग इमेज पढ़ सकता है। दोनों एंट्री का स्रोत, मेटाडेटा, सबफ़ोल्डर, मैनिफ़ेस्ट और रिविज़न एक जैसे रखें। लक्ष्य पर `delete_problematic_images` चालू करें और दोनों में टेक्स्ट व लेटेंट ऑन-डिमांड एन्कोड करें। एरर स्कैन या पूरे व्यू की ज़रूरत वाली सुविधाएँ इंडेक्स का इस्तेमाल करती हैं।
- यदि शार्ड कैटलॉग भौतिक पंक्तियों की संख्या देता है, तो सख्त एपोक सीमा वाले रन (`num_train_epochs` के साथ `max_train_steps=0` सहित) भी विंडो के हिसाब से डेटा तैयार कर सकते हैं। यह संख्या लर्निंग रेट शेड्यूल और प्रगति सूचक की ऊपरी सीमा तय करती है। फ़िल्टर और आस्पेक्ट रेशियो बकेट में बचे अधूरे बैच से एपोक छोटा हो सकता है। शार्ड-स्थानीय सैंपलिंग अधूरे बैच छोड़ देती है और उपलब्ध बैच समाप्त होने पर एपोक पूरा होता है।
- Webshart की नेटिव सैंपलिंग नीति में `scan_for_errors` सीमित आकार के बैचों में तैयार व्यू की VAE प्रविष्टियाँ जाँचता है। अमान्य मान या स्थानिक आयाम वाले पढ़े गए लैटेंट हटाने के लिए `vae_cache_scan_behaviour: recreate` सेट करें। तैयार व्यू अपरिवर्तनीय है।
- इंडेक्स वाली तैयारी स्वीकृत नमूनों का इंडेक्स डिस्क पर लिखती है। इंडेक्स और नमूनों की ज्यामिति के लिए जगह रखें। नेटिव VAE और कंडीशनिंग इमेज की कैश कुंजियों में स्रोत की सामग्री, तैयार ज्यामिति और एन्कोडर की सेटिंग शामिल होती हैं। मॉडल वज़न बदलने या पुराने सैंपलर से माइग्रेट करने पर ये इमेज आर्टिफ़ैक्ट दोबारा बनाने पड़ सकते हैं। कैप्शन एम्बेडिंग की कुंजियों का फ़ॉर्मैट पहले जैसा रहता है।
- `webshart.caption_key` से caption फ़ील्ड चुन सकते हैं: एक कुंजी के लिए `"long_caption"` या कई कुंजियों को क्रम से लेने के लिए `["long_caption", "short_caption"]` दें। कुंजियाँ सीधे नाम के रूप में मिलाई जाती हैं: पहले sample के JSON metadata में, फिर indexed metadata में, और अंत में उनके `captions` dictionaries की नामित entries में। कुंजी जिस पहले स्थान पर मिलती है, वही उपयोग होता है। String और list के मान अलग caption विकल्प बनते हैं, एक prompt में जोड़े नहीं जाते। अनुपस्थित या खाली मान छोड़ दिए जाते हैं; `caption_strategy: "webshart"` के साथ चुने हुए captions न होने पर sample छोड़ दिया जाता है, भले ही उसमें default caption या `.txt` sidecar हो। यह विकल्प न देने पर default lookup बना रहता है। JSON सामग्री index में न होने पर JSON sidecar पढ़ा जाता है। Caption और bucket caches चुनी गई कुंजियों के अनुसार अलग रखे जाते हैं। WebUI की Webshart settings में हर पंक्ति पर एक कुंजी लिखें। JSON sidecar पढ़ने के लिए configured Webshart shard cache इस्तेमाल होता है; caption lookup image payload को decode या materialize नहीं करता।
- Parquet के सहायक इंडेक्स में हर भौतिक पंक्ति के लिए बूलियन `caption_present` फ़ील्ड दी जा सकती है। यह बताती है कि कॉन्फ़िगर किए गए डिफ़ॉल्ट कैप्शन कॉलम में टेक्स्ट है या नहीं। बकेट बनाते समय इस फ़ील्ड का उपयोग होता है और प्रशिक्षण के लिए चुने गए नमूनों का टेक्स्ट बाद में पढ़ा जाता है। फ़्लैग गायब या null होने पर, कस्टम कैप्शन कुंजी चुनने पर या कैप्शन के टेक्स्ट पर फ़िल्टर लगाने पर कैप्शन कॉलम सीधे पढ़े जाते हैं। रिप्लेसमेंट मोड में सहायक मेटाडेटा में कैप्शन टेक्स्ट रखें। ओवरले मोड में यह सोर्स शार्ड में रह सकता है।
- `webshart_optimize_captions` (alternate spelling `webshart_optimise_captions`; `webshart` block के अंदर `optimize_captions`/`optimise_captions` भी accepted हैं) startup पर caption layout probe करता है और, जब captions metadata index की बजाय `.txt`/`.json` sidecar tar members में हों, उन्हें एक बार local Webshart metadata cache में fold कर देता है। इसके बिना, sidecar-caption datasets (जैसे `laion/conceptual-captions-12m-webdataset`) को हर बार captions enumerate होने पर — startup, checkpointing और model card generation में — प्रति sample एक range read की कीमत चुकानी पड़ती है। जिन datasets की metadata में captions पहले से embedded हैं, वे coalescing अपने आप skip कर देते हैं।

#### S3 पर Parquet इमेज बाइट्स

`webshart.format: "parquet"` से स्थानीय, Hub या S3 में संग्रहीत इमेज पढ़ें। `source` में `s3://bucket` या `s3://bucket/prefix` दें। वैकल्पिक `webshart.manifest` स्रोत के सापेक्ष कैप्चर विवरण फ़ाइल चुनता है। SimpleTuner के लिए Webshart 0.9.10 या नया संस्करण चाहिए।

`webshart.columns` से `image`, `captions`, `width`, `height` को स्रोत कॉलम से जोड़ें; छोड़े गए नाम यही डिफ़ॉल्ट लेते हैं। इमेज बाइनरी कॉलम या `bytes` वाला स्ट्रक्चर हो सकती है। `url_status != "ok"` या खाली `stored_bytes` वाली पंक्तियाँ वास्तविक पंक्ति सूचकांक बदले बिना हटती हैं। आयाम रहित पंक्तियाँ बकेट में नहीं आतीं। मूल URL डाउनलोड नहीं होते। SimpleTuner अंत का मार्कर जोड़कर कुछ अधूरे JPEG ठीक कर सकता है। इंडेक्स वाली नेटिव तैयारी में उन नमूनों को बाहर रखने के लिए `delete_problematic_images` चालू करें जो फिर भी डिकोड नहीं होते। यह विकल्प बंद होने पर बैच लोड करते समय डिकोड विफल होने से प्रशिक्षण रुक जाता है और त्रुटि संदेश नमूने की पहचान बताता है।

मौजूदा शीर्ष-स्तरीय विकल्प `aws_region_name`, `aws_endpoint_url`, `aws_access_key_id`, `aws_secret_access_key`, `aws_session_token`, `aws_max_pool_connections` उपयोग करें। endpoint में bucket न जोड़ें; डिफ़ॉल्ट 32 समवर्ती S3 अनुरोध हैं। कुंजियाँ न देने पर Webshart पहले होस्ट के AWS पर्यावरण चर, वेब पहचान या कंटेनर क्रेडेंशियल देखता है, फिर साझा AWS प्रोफ़ाइल की स्थिर कुंजियाँ देखता है। नाम वाली प्रोफ़ाइल चुनने के लिए `AWS_PROFILE` का उपयोग करें। प्रोफ़ाइल S3 एंडपॉइंट और क्षेत्र भी दे सकती है। जब `AWS_PROFILE` सेट न हो, तब मिलते हुए S3 एंडपॉइंट वाली प्रोफ़ाइल अपनी कुंजियाँ देती है। डेटासेट स्कैन WebUI सर्वर के क्रेडेंशियल उपयोग करते हैं। दूरस्थ प्रशिक्षण वर्कर के क्रेडेंशियल उपयोग करता है। डेटासेट की प्रतियाँ एंडपॉइंट और क्षेत्र रखती हैं और क्रेडेंशियल छोड़ देती हैं।

Rust GIL के बाहर हस्ताक्षर, range अनुरोध, स्ट्रीमिंग कैश डाउनलोड और समानांतर row-group डिकोडिंग करता है। `webshart.parallel_downloads` बैच की row-group समवर्तिता भी सीमित करता है। पूरे शार्ड का कैश डिफ़ॉल्ट 25 GB है; `webshart.shard_cache_gb: 0` पर range पढ़ाई होती है। संग्रहीत प्रारूप बना रहता है; JPEG XL के लिए `pillow-jxl-plugin` चाहिए। `webshart_optimize_captions` केवल tar sidecars के लिए है।

सीमित बेंचमार्क: `PYTHONPATH=. .venv/bin/python scripts/benchmark_webshart.py dataset.json --samples 256 --batch-size 32 --repeats 2`। discovery, metadata, decode गति, विफलताएँ और resident memory मापी जाती हैं, पूरा training step नहीं।

Parquet bucket cache कैटलॉग fingerprint के अनुसार अलग रहता है। Serialized workers कैटलॉग बदलाव अस्वीकार करते हैं और पढ़ते समय shard सूचकांक तथा part path मिलाए जाते हैं। Snapshot बदलने पर dataset दोबारा खोलें।

#### Captions को पहले से optimize करना

यही coalescing Webshart CLI से भी उपलब्ध है, जो repaired metadata publish भी कर सकती है ताकि dataset के सभी consumers को runtime option के बिना फायदा मिले:

```bash
webshart optimize-captions \
  --source organization/dataset \
  --metadata organization/dataset-metadata \
  --destination caption-metadata \
  --shard-cache-dir cache/shards \
  --push-to-hub organization/dataset-metadata
```

`--destination` एक portable per-shard metadata tree लिखता है, और `--push-to-hub` उसे metadata repository पर upload करता है; बाद में dataloader के `metadata` option को उसी repository पर point करें। `--shard-cache-dir` से coalescing हर sidecar के लिए एक range read करने की बजाय पूरी तरह cached shards reuse कर पाती है।

## Custom aspect ratio‑to‑resolution mapping

जब SimpleTuner पहली बार चलता है, तो यह resolution‑specific aspect mapping lists बनाता है जो decimal aspect‑ratio मान को target pixel size से जोड़ते हैं।

आप custom mapping बना सकते हैं जो trainer को उसके अपने calculations की बजाय आपकी चुनी हुई target resolution के अनुसार adjust करने पर मजबूर करे। यह functionality आपके जोखिम पर है, क्योंकि गलत कॉन्फ़िगरेशन से नुकसान हो सकता है।

Custom mapping बनाने के लिए:

- उदाहरण (नीचे) के अनुसार एक फ़ाइल बनाएँ
- फ़ाइल का नाम `aspect_ratio_map-{resolution}.json` फ़ॉर्मैट में रखें
  - `resolution=1.0` / `resolution_type=area` के लिए mapping filename `aspect_resolution_map-1.0.json` होगा
- फ़ाइल को `--output_dir` में रखें
  - यही वह स्थान है जहाँ आपके checkpoints और validation images मिलेंगे
- किसी अतिरिक्त कॉन्फ़िगरेशन flags या options की आवश्यकता नहीं है। सही नाम और स्थान होने पर यह स्वतः discover और उपयोग हो जाएगी।

### Example mapping configuration

यह SimpleTuner द्वारा generated एक example aspect ratio mapping है। आपको इसे manual कॉन्फ़िगर करने की आवश्यकता नहीं है, क्योंकि trainer इसे स्वतः बनाएगा। लेकिन resulting resolutions पर पूरी तरह नियंत्रण के लिए, ये mappings modification के लिए शुरुआती बिंदु के रूप में दी जाती हैं।

- dataset में 1 मिलियन से अधिक images थीं
- dataloader `resolution` `1.0` पर सेट था
- dataloader `resolution_type` `area` पर सेट था

यह सबसे सामान्य कॉन्फ़िगरेशन है और 1 megapixel मॉडल के लिए trainable aspect buckets की सूची है।

```json
{
    "0.07": [320, 4544],    "0.38": [640, 1664],    "0.88": [960, 1088],    "1.92": [1472, 768],    "3.11": [1792, 576],    "5.71": [2560, 448],
    "0.08": [320, 3968],    "0.4": [640, 1600],     "0.89": [1024, 1152],   "2.09": [1472, 704],    "3.22": [1856, 576],    "6.83": [2624, 384],
    "0.1": [320, 3328],     "0.41": [704, 1728],    "0.94": [1024, 1088],   "2.18": [1536, 704],    "3.33": [1920, 576],    "7.0": [2688, 384],
    "0.11": [384, 3520],    "0.42": [704, 1664],    "1.06": [1088, 1024],   "2.27": [1600, 704],    "3.44": [1984, 576],    "8.0": [3072, 384],
    "0.12": [384, 3200],    "0.44": [704, 1600],    "1.12": [1152, 1024],   "2.5": [1600, 640],     "3.88": [1984, 512],
    "0.14": [384, 2688],    "0.46": [704, 1536],    "1.13": [1088, 960],    "2.6": [1664, 640],     "4.0": [2048, 512],
    "0.15": [448, 3008],    "0.48": [704, 1472],    "1.2": [1152, 960],     "2.7": [1728, 640],     "4.12": [2112, 512],
    "0.16": [448, 2816],    "0.5": [768, 1536],     "1.36": [1216, 896],    "2.8": [1792, 640],     "4.25": [2176, 512],
    "0.19": [448, 2304],    "0.52": [768, 1472],    "1.46": [1216, 832],    "3.11": [1792, 576],    "4.38": [2240, 512],
    "0.24": [512, 2112],    "0.55": [768, 1408],    "1.54": [1280, 832],    "3.22": [1856, 576],    "5.0": [2240, 448],
    "0.26": [512, 1984],    "0.59": [832, 1408],    "1.83": [1408, 768],    "3.33": [1920, 576],    "5.14": [2304, 448],
    "0.29": [576, 1984],    "0.62": [832, 1344],    "1.92": [1472, 768],    "3.44": [1984, 576],    "5.71": [2560, 448],
    "0.31": [576, 1856],    "0.65": [832, 1280],    "2.09": [1472, 704],    "3.88": [1984, 512],    "6.83": [2624, 384],
    "0.34": [640, 1856],    "0.68": [832, 1216],    "2.18": [1536, 704],    "4.0": [2048, 512],     "7.0": [2688, 384],
    "0.38": [640, 1664],    "0.74": [896, 1216],    "2.27": [1600, 704],    "4.12": [2112, 512],    "8.0": [3072, 384],
    "0.4": [640, 1600],     "0.83": [960, 1152],    "2.5": [1600, 640],     "4.25": [2176, 512],
    "0.41": [704, 1728],    "0.88": [960, 1088],    "2.6": [1664, 640],     "4.38": [2240, 512],
    "0.42": [704, 1664],    "0.89": [1024, 1152],   "2.7": [1728, 640],     "5.0": [2240, 448],
    "0.44": [704, 1600],    "0.94": [1024, 1088],   "2.8": [1792, 640],     "5.14": [2304, 448]
}
```

Stable Diffusion 1.5 / 2.0-base (512px) मॉडल्स के लिए, निम्न mapping काम करेगा:

```json
{
    "1.3": [832, 640], "1.0": [768, 768], "2.0": [1024, 512],
    "0.64": [576, 896], "0.77": [640, 832], "0.79": [704, 896],
    "0.53": [576, 1088], "1.18": [832, 704], "0.85": [704, 832],
    "0.56": [576, 1024], "0.92": [704, 768], "1.78": [1024, 576],
    "1.56": [896, 576], "0.67": [640, 960], "1.67": [960, 576],
    "0.5": [512, 1024], "1.09": [768, 704], "1.08": [832, 768],
    "0.44": [512, 1152], "0.71": [640, 896], "1.4": [896, 640],
    "0.39": [448, 1152], "2.25": [1152, 512], "2.57": [1152, 448],
    "0.4": [512, 1280], "3.5": [1344, 384], "2.12": [1088, 512],
    "0.3": [448, 1472], "2.71": [1216, 448], "8.25": [2112, 256],
    "0.29": [384, 1344], "2.86": [1280, 448], "6.2": [1984, 320],
    "0.6": [576, 960]
}
```
