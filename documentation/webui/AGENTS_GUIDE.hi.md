# एजेंट

SimpleTuner Agents, SimpleTuner सर्वर पर एक कोडिंग असिस्टेंट चलाता है। सवाल पूछने, कॉन्फ़िगरेशन तैयार करने या किसी समस्या की जाँच करने के लिए **Interact** इस्तेमाल करें। किसी ट्रेनिंग जॉब पर टेम्पलेट चलाने के लिए **Runs** इस्तेमाल करें। रन मैन्युअल रूप से या किसी इवेंट से शुरू हो सकता है। चैट का सेशन ID और स्वतंत्र एजेंट रन का ID अलग हैं।

## CLI सेट अप करें { #setup }

अगर सर्वर नहीं चल रहा है, तो `simpletuner server` शुरू करें। सर्वर पर अपनी चुनी हुई कोडिंग CLI इंस्टॉल करें और उसी खाते से साइन इन करें जिससे SimpleTuner चलता है। उदाहरण के लिए, Codex इंस्टॉल है और साइन-इन हो चुका है तो:

```bash
simpletuner agents config show
simpletuner agents config set --backend codex --enabled
simpletuner agents interact --metadata
```

`config set` सिर्फ़ दिए गए विकल्प बदलता है। Agents सक्षम करने से टेम्पलेट के ऑटोमैटिक ट्रिगर चालू नहीं होते। मॉडल चुनने के लिए `config set --model MODEL_ID` इस्तेमाल करें। बैकएंड में डिफ़ॉल्ट मॉडल उपलब्ध हो तो इसे खाली छोड़ सकते हैं। Ollama के लिए मॉडल चुनना ज़रूरी है और वह कोडिंग टूल के लिए Codex CLI का इस्तेमाल करता है। सर्वर के Ollama मॉडल देखने के लिए `simpletuner agents config models` चलाएँ।

क्लाइंट डिफ़ॉल्ट रूप से `http://localhost:8001` से जुड़ता है। रिमोट सर्वर के लिए `SIMPLETUNER_HOST` और `SIMPLETUNER_PORT` सेट करें। HTTPS के लिए `SIMPLETUNER_SSL_ENABLED=true` और `SIMPLETUNER_API_KEY` में एडमिन API कुंजी सेट करें। बैकएंड सर्वर के वर्कस्पेस में अपनी फ़ाइल और शेल अनुमतियों के साथ चलता है। क्लाइंट मशीन का पाथ रिमोट एजेंट को तभी दिखेगा जब सर्वर भी उसे पढ़ सके।

## प्रॉम्प्ट भेजें { #prompt }

छोटे अनुरोध के लिए `--prompt` और लंबे अनुरोध के लिए `--stdin` इस्तेमाल करें। `--json` stdout पर एक परिणाम देता है, जिसमें `reply`, `session_id` और `revision` हैं। प्रगति stderr पर आती है। `--env` से **पहले से सेव** एनवायरनमेंट का संदर्भ दें। उसका डेटासेट सारांश जोड़ने के लिए `--include-datasets` दें। टेम्पलेट को पृष्ठभूमि के तौर पर देने के लिए पहले संदेश में `--template ID` इस्तेमाल करें।

```bash
simpletuner agents interact --env studio-portraits-sdxl \
  --prompt "सेव की गई लर्निंग रेट कितनी है और यह वैल्यू कहाँ से आई?" --json

simpletuner agents interact --sessions
simpletuner agents interact --session "$SESSION_ID" --history
simpletuner agents interact --session "$SESSION_ID" --env studio-portraits-sdxl \
  --prompt "बिना सेव किए दिखाएँ कि इसे 0.0001 करने पर क्या बदलेगा।"
```

`SESSION_ID` में पहले जवाब या `--sessions` से मिला ID रखें। सेव की गई सेटिंग की ज़रूरत वाले अगले अनुरोधों में वही `--env` दें। लंबित ट्रेनिंग इवेंट के लिए `--session "$SESSION_ID" --wait` इस्तेमाल करें। ट्रेनिंग जारी रखते हुए प्रतीक्षा रद्द करने के लिए `--session "$SESSION_ID" --cancel-wait` इस्तेमाल करें।

## डेटासेट फ़ोल्डर से एनवायरनमेंट बनाएँ { #dataset-to-environment }

यह उदाहरण इमेज और उनसे मेल खाने वाले `.txt` कैप्शन वाले फ़ोल्डर से SDXL LoRA एनवायरनमेंट बनाता है। पाथ और हार्डवेयर को ट्रेनर की पहुँच वाले वास्तविक विकल्पों से बदलें। ऐसा नाम चुनें जिसका पहले इस्तेमाल न हुआ हो। अभी `--env` न दें, क्योंकि नया एनवायरनमेंट मौजूद नहीं है।

```bash
simpletuner agents interact --stdin <<'PROMPT'
studio-portraits-sdxl नाम से एक नया SimpleTuner एनवायरनमेंट बनाएँ।
24 GB VRAM वाली एक CUDA GPU पर स्टैंडर्ड SDXL base LoRA ट्रेन करना है।
डेटासेट सर्वर पर /data/datasets/studio-portraits में है।

इमेज, उनके आकार और उनसे मेल खाने वाले .txt कैप्शन जाँचें।
मौजूद कैप्शन फ़ाइलें इस्तेमाल करें। कैप्शन न मिलने पर दूसरी रणनीति
चुनने से पहले मुझसे पूछें। इस वर्शन की सेटिंग के लिए SimpleTuner की
SDXL गाइड और डेटालोडर रेफ़रेंस देखें।

सर्वर की सक्रिय कॉन्फ़िगरेशन डायरेक्टरी में नया सबफ़ोल्डर बनाकर पूरे
config.json और multidatabackend.json सेव करें। data_backend_config को
इमेज डेटासेट, VAE कैश और टेक्स्ट एम्बेडिंग कैश वाले डेटालोडर से जोड़ें।
LoRA, बैच, लर्निंग रेट, चेकपॉइंट और वैलिडेशन के लिए संयमित सेटिंग
चुनें और इस एनवायरनमेंट का आउटपुट फ़ोल्डर अलग रखें।

मूल डेटासेट न बदलें, किसी एनवायरनमेंट को ओवरराइट न करें और ट्रेनिंग
शुरू न करें। जॉब चलाए बिना जो जाँच संभव हो, वह करें। सेव की गई फ़ाइलें,
डेटासेट और आउटपुट पाथ, समीक्षा करने वाली सेटिंग और छूटी हुई जाँचें बताएँ।
अगर पढ़ने या लिखने की अनुमति नहीं है, तो कारण और कॉन्फ़िगरेशन का मसौदा
दें, लेकिन फ़ाइलें सेव होने का दावा न करें।
PROMPT
```

अगर एजेंट और जानकारी माँगे, तो लौटाए गए सेशन ID से जारी रखें या टर्मिनल चैट में वही सेशन खोलें। अगर वह सिर्फ़ मसौदा दे सका, तो फ़ाइलें जाँचकर सर्वर पर सेव करें। एनवायरनमेंट सेव होने के बाद, जॉब सबमिट किए बिना जाँचें कि SimpleTuner उसे लोड कर पा रहा है:

```bash
simpletuner jobs submit studio-portraits-sdxl --dry-run
```

मॉडल की लागू सेटिंग, कैप्शन रणनीति, कैश और आउटपुट पाथ, और जहाँ जॉब चलेगी, उसकी समीक्षा करें। ड्राई रन सेव किया हुआ कॉन्फ़िगरेशन जाँचता है और शेड्यूलिंग की जानकारी देता है। यह पूरे डेटासेट पर नहीं चलता और न ही पुष्टि करता है कि बैच मेमोरी में समाएगा। एजेंट की पसंद की समीक्षा के लिए [SDXL गाइड](../quickstart/SDXL.hi.md) और [डेटालोडर रेफ़रेंस](../DATALOADER.hi.md) देखें।

## टर्मिनल में चैट करें { #terminal-chat }

टर्मिनल में बिना संदेश वाले विकल्प के `simpletuner agents interact` चलाने पर TUI खुलती है। किसी सेव किए हुए एनवायरनमेंट से शुरू करें या एकल प्रॉम्प्ट से शुरू की गई बातचीत वापस खोलें:

```bash
simpletuner agents interact --env studio-portraits-sdxl --include-datasets
simpletuner agents interact --session "$SESSION_ID"
```

- संदेश टाइप करके **Enter** दबाएँ। कमांड के लिए `/help`, बातचीत की सूची के लिए `/sessions`, पुरानी बातचीत खोलने के लिए `/open ID` और नई बातचीत के लिए `/new` इस्तेमाल करें।
- `/envs` से एनवायरनमेंट देखें, `/env NAME` से एक चुनें और `/datasets on` से डेटासेट का संदर्भ जोड़ें। `/switch` एजेंट का सुझाव सिर्फ़ इस चैट में स्वीकार करता है। WebUI की पसंद नहीं बदलती।
- लंबित फ़ॉर्म को एक-एक फ़ील्ड करके भरने के लिए `/fill` इस्तेमाल करें। डेटासेट पाथ के लिए `/browse FIELD [PATH]` से अनुमत पाथ देखें और `/more` से अगला पेज खोलें।
- दूसरे क्लाइंट से चैट बदली हो तो `/reload` इस्तेमाल करें। बाहर निकलने के लिए `/quit` या **Ctrl+C** दबाएँ।

## ट्रेनिंग जॉब पर दोबारा इस्तेमाल होने वाला प्रॉम्प्ट चलाएँ { #autonomous-runs }

टेम्पलेट में स्वतंत्र रन के निर्देश रहते हैं। यह उदाहरण मैन्युअल निदान का टेम्पलेट बनाता है। सूची और स्टार्ट कमांड में दिखे ID को `TEMPLATE_ID`, `JOB_ID` और `RUN_ID` में रखें।

```bash
cat > diagnosis.txt <<'PROMPT'
{config_name} एनवायरनमेंट की {job_id} जॉब के लॉग देखें।
सबूत से पुष्ट होने वाला पहला कारण समझाएँ और उसकी पुष्टि के लिए एक जाँच सुझाएँ।
फ़ाइलें न बदलें, ट्रेनिंग दोबारा न चलाएँ और कुछ भी प्रकाशित न करें।
PROMPT

simpletuner agents templates create diagnosis.txt --name Diagnosis
simpletuner agents templates list
simpletuner agents runs jobs --env studio-portraits-sdxl
simpletuner agents templates render "$TEMPLATE_ID" --env studio-portraits-sdxl --job "$JOB_ID"
simpletuner agents runs start --template "$TEMPLATE_ID" --job "$JOB_ID"
simpletuner agents runs show "$RUN_ID"
simpletuner agents runs log "$RUN_ID"
```

`templates render` रन शुरू किए बिना तैयार प्रॉम्प्ट का प्रीव्यू दिखाता है। सिर्फ़ प्रॉम्प्ट बदलने से मेटाडेटा बना रहता है। ऑटोमैटिक इवेंट और सीमा के लिए `templates triggers` इस्तेमाल करें। किसी ख़ास विफल रन को देखा हुआ मार्क करने के लिए `runs show` का `failure_version`, `runs acknowledge "$RUN_ID" --version VERSION` में दें।
टेम्पलेट बनाने या बदलने के लिए UTF-8 प्रॉम्प्ट फ़ाइल या `templates export` से मिला JSON दें। किसी जॉब का संदर्भ दिए बिना प्रीव्यू के लिए `--job` छोड़ दें। Agents बंद होने पर भी प्रीव्यू काम करता है और उसमें सर्वर के पाथ हो सकते हैं।

## WebUI में Agents इस्तेमाल करें { #webui }

विज़ुअल सेटअप और **Interact**, **Templates** तथा **Runs** के लिए **Administration → Agents** खोलें। गोल रोबोट बटन से फ़्लोटिंग चैट भी खुलती है। इसकी प्राथमिकताएँ `simpletuner agents config launcher` से देखें। ब्राउज़र के चरणों, रन हिस्ट्री और लॉग व्यूअर के लिए [Web UI ट्यूटोरियल में Agents](TUTORIAL.hi.md#notification-agents) देखें।

Interact में हार्नेस से मिलने वाला हर नया आउटपुट 90 सेकंड का निष्क्रियता टाइमर फिर शुरू करता है, भले ही टूल का चरण वही हो। आउटपुट बंद होने पर समय सीमा समाप्त हो सकती है।
