# SimpleTuner WebUI ट्यूटोरियल

## परिचय

यह ट्यूटोरियल आपको SimpleTuner Web इंटरफ़ेस शुरू करने में मदद करेगा।

## आवश्यकताओं की इंस्टॉलेशन

Ubuntu सिस्टम पर आवश्यक पैकेज इंस्टॉल करने से शुरू करें:

```bash
apt -y install python3.13-venv python3.13-dev
apt -y install libopenmpi-dev openmpi-bin cuda-toolkit-12-8 libaio-dev # यदि आप DeepSpeed उपयोग कर रहे हैं
apt -y install ffmpeg # यदि वीडियो मॉडल ट्रेन कर रहे हैं
```

## Workspace डायरेक्टरी बनाना

एक workspace में आपकी configurations, output models, validation images, और संभवतः datasets शामिल होते हैं।

Vast या समान providers पर आप `/workspace/simpletuner` डायरेक्टरी उपयोग कर सकते हैं:

```bash
mkdir -p /workspace/simpletuner
export SIMPLETUNER_WORKSPACE=/workspace/simpletuner
cd $SIMPLETUNER_WORKSPACE
```

यदि आप इसे अपने home डायरेक्टरी में बनाना चाहते हैं:
```bash
mkdir ~/simpletuner-workspace
export SIMPLETUNER_WORKSPACE=~/simpletuner-workspace
cd $SIMPLETUNER_WORKSPACE
```

## Workspace में SimpleTuner इंस्टॉल करना

Dependencies इंस्टॉल करने के लिए virtual environment बनाएँ:

```bash
python3.13 -m venv .venv
. .venv/bin/activate
```

### CUDA-विशिष्ट dependencies

NVIDIA उपयोगकर्ताओं को सही dependencies के लिए CUDA extras इस्तेमाल करनी होंगी:

```bash
pip install -e 'simpletuner[cuda]' --extra-index-url https://download.pytorch.org/whl/cu132
# CUDA 13 / Blackwell users (NVIDIA B-series GPUs):
# pip install -e 'simpletuner[cuda13]' --extra-index-url https://download.pytorch.org/whl/cu132
# या, यदि आपने git से clone किया है:
# pip install -e '.[cuda]' --extra-index-url https://download.pytorch.org/whl/cu132
```

Apple और ROCm हार्डवेयर के उपयोगकर्ताओं के लिए अन्य extras हैं, [installation निर्देश](../INSTALL.md) देखें।

## सर्वर शुरू करना

SSL के साथ पोर्ट 8080 पर सर्वर शुरू करने के लिए:

```bash
# DeepSpeed के लिए CUDA_HOME को सही लोकेशन पर पॉइंट करना होगा
export CUDA_HOME=/usr/local/cuda-12.8
export LIBRARY_PATH=$CUDA_HOME/targets/x86_64-linux/lib/stubs:$LIBRARY_PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$CUDA_HOME/targets/x86_64-linux/lib/stubs:$LD_LIBRARY_PATH

simpletuner server --ssl --port 8080
```

अब अपने ब्राउज़र में https://localhost:8080 खोलें।

आपको SSH के जरिए पोर्ट फॉरवर्ड करना पड़ सकता है, उदाहरण के लिए:

```bash
ssh -L 8080:localhost:8080 user@remote-server
```

> **टिप:** यदि आपके पास पहले से कोई configuration environment (जैसे पहले के CLI उपयोग से) है, तो आप `--env` के साथ सर्वर शुरू कर सकते हैं ताकि सर्वर तैयार होते ही ट्रेनिंग अपने आप शुरू हो जाए:
>
> ```bash
> simpletuner server --ssl --port 8080 --env my-training-config
> ```
>
> `--env` के साथ सर्वर तैयार होते ही ट्रेनिंग शुरू हो जाती है। इसे खुद शुरू करने के लिए WebUI में एनवायरनमेंट चुनें और **Run** पर क्लिक करें।

## पहली बार सेटअप: admin अकाउंट बनाना

स्थानीय ट्रेनिंग एकल-उपयोगकर्ता मोड में चल सकती है। बहु-उपयोगकर्ता पहुँच या प्रबंधित Cloudflare Tunnel चालू करने के लिए **Manage Users** खोलें, पहला व्यवस्थापक खाता बनाएँ और साइन इन करें।

अपना email, username, और एक सुरक्षित पासवर्ड दर्ज करें। इस अकाउंट में पूर्ण प्रशासनिक अधिकार होंगे।

### Users प्रबंधन

सेटअप के बाद, आप **Manage Users** पेज से users मैनेज कर सकते हैं (admin के रूप में लॉगिन होने पर sidebar से उपलब्ध):

- **Users tab**: user अकाउंट बनाना, संपादित करना, और हटाना। permission levels असाइन करना (viewer, researcher, lead, admin)।
- **Levels tab**: finer-grained access control के साथ कस्टम permission levels परिभाषित करना।
- **Auth Providers tab**: single sign-on के लिए external authentication (OIDC, LDAP) कॉन्फ़िगर करना।
- **Registration tab**: नए users के self-register करने को नियंत्रित करना (डिफ़ॉल्ट से disabled)।

### Automation के लिए API keys

Users अपनी प्रोफ़ाइल या admin पैनल से scripted access के लिए API keys बना सकते हैं। API keys `st_` prefix का उपयोग करते हैं और `X-API-Key` header के साथ उपयोग किए जा सकते हैं:

```bash
curl -s http://localhost:8080/api/training/status \
  -H 'X-API-Key: st_your_key_here'
```

> **नोट:** निजी/आंतरिक deployments के लिए public registration बंद रखें और users को admin पैनल से मैन्युअली बनाएं।

## WebUI का उपयोग

### Onboarding स्टेप्स

पेज लोड होने के बाद, आपके environment को सेटअप करने के लिए onboarding प्रश्न पूछे जाएंगे।

**Create Your First Environment** चरण में आप **Set up with agent** चुन सकते हैं। यदि Agents बंद है, तो कोई इंस्टॉल किया हुआ कोडिंग टूल चुनकर उसे चालू करें। आपके चुने विकल्पों के साथ फ़्लोटिंग चैट खुलेगी और सेटअप पूरा करने के लिए एजेंट बाकी जानकारी पूछेगा।

#### Configuration directory

विशेष configuration मान `configs_dir` एक फ़ोल्डर की ओर इंगित करता है जिसमें आपकी सभी SimpleTuner configurations होती हैं, जिन्हें subdirectories में व्यवस्थित करने की सलाह है - **Web UI यह आपके लिए कर देगा**:

```
configs/
├── an-environment-named-something
│   ├── config.json
│   ├── lycoris_config.json
│   └── multidatabackend-DataBackend-Name.json
```

<img width="429" height="640" alt="image" src="https://github.com/user-attachments/assets/4be22081-f13d-4aed-a87c-2313ddefc8a4" />

##### कमांड-लाइन उपयोग से माइग्रेशन

यदि आप पहले बिना WebUI के SimpleTuner उपयोग कर रहे थे, तो आप अपने मौजूदा config/ फ़ोल्डर को पॉइंट कर सकते हैं और आपके सभी environments अपने आप discover हो जाएंगे।

#### आउटपुट डायरेक्टरी

वह डायरेक्टरी चुनें जहाँ SimpleTuner चेकपॉइंट और वैलिडेशन इमेज सहेजेगा। फिर **Save & Continue** चुनें।

[![सेटअप विज़ार्ड में आउटपुट डायरेक्टरी](screenshots/onboarding-output.png)](screenshots/onboarding-output.png)

#### (Multi-)GPU चयन और कॉन्फ़िगरेशन

डिफ़ॉल्ट paths कॉन्फ़िगर करने के बाद, आप multi-GPU कॉन्फ़िगरेशन वाले स्टेप पर पहुँचेंगे (NVIDIA सिस्टम पर चित्रित)

<img width="429" height="640" alt="image" src="https://github.com/user-attachments/assets/61d5a7bc-0a02-4a0a-8df0-207cce4b7bc1" />

यदि आपके पास कई GPUs हैं और आप सिर्फ दूसरे GPU का उपयोग करना चाहते हैं, तो आप यहाँ यह सेट कर सकते हैं।

कई GPU इस्तेमाल करते समय जाँचें कि डेटासेट [प्रभावी बैच साइज़](#multi-gpu-batch-size-considerations) के लिए पर्याप्त है।

#### अपना पहला training environment बनाना

यदि आपके `configs_dir` में कोई pre-existing configurations नहीं मिलीं, तो आपको **अपना पहला training environment** बनाने के लिए कहा जाएगा।

परिवेश को नाम दें और मॉडल परिवार व वेरिएंट चुनें। किसी मौजूदा उदाहरण से शुरुआत करने के लिए **Bootstrap From Example** चुनें। सहेजने के लिए **Create Environment** या चैट में आगे बढ़ने के लिए **Set up with agent** चुनें।

[![पहला परिवेश बनाने का फ़ॉर्म और एजेंट का विकल्प](screenshots/onboarding-first-environment.png)](screenshots/onboarding-first-environment.png)

### Training environments के बीच स्विच करना

यदि आपके पास pre-existing configuration environments थे, तो वे इस drop-down मेनू में दिखेंगे।

अन्यथा, onboarding के दौरान बनाया गया विकल्प पहले से चयनित और सक्रिय होगा।

<img width="448" height="225" alt="image" src="https://github.com/user-attachments/assets/66fef6a9-2040-47fd-b22d-918470677992" />

**Manage Configs** का उपयोग करके `Environment` टैब पर जाएँ जहाँ आपके environments, dataloader और अन्य configurations की सूची मिलती है।

### Configuration wizard

मैंने एक व्यापक setup wizard बनाने पर काफी मेहनत की है, जो आपको सबसे महत्वपूर्ण सेटिंग्स को आसानी से कॉन्फ़िगर करने में मदद करेगा।

किसी भी चरण में **Send to agent** चुनकर अपने चयन के साथ फ़्लोटिंग चैट में आगे बढ़ें। अगर कोई बातचीत या ड्राफ़्ट पहले से है, तो आप उसे रख सकते हैं या विज़ार्ड के लिए नई चैट शुरू कर सकते हैं।

<img width="470" height="358" alt="image" src="https://github.com/user-attachments/assets/e4bf1a4e-716c-4101-b753-e9e24bb42d8a" />

साइडबार में **Wizard** खोलें। **Model Family** में ट्रेनिंग के लिए आर्किटेक्चर चुनें। अगर उस परिवार में कई वेरिएंट हैं, तो अगले चरण में एक चुनें।

[![विज़ार्ड में मॉडल परिवारों की सूची](screenshots/wizard-model-family.png)](screenshots/wizard-model-family.png)

#### LoRA मॉडल विकल्प

यदि आप LoRA ट्रेन करना चाहते हैं, तो यहाँ आप model quantisation विकल्प सेट कर पाएँगे।

सामान्य तौर पर, यदि आप Stable Diffusion प्रकार का मॉडल ट्रेन नहीं कर रहे हैं, तो int8-quanto की सिफारिश की जाती है क्योंकि यह गुणवत्ता को नुकसान नहीं पहुँचाता और बड़े batch sizes की अनुमति देता है।

Cosmos2, Sana, और PixArt जैसे छोटे मॉडल्स को quantisation पसंद नहीं होता।

<img width="508" height="600" alt="image" src="https://github.com/user-attachments/assets/c2e721f2-b4da-4cd0-84fd-7ac81993e87c" />

#### Full-rank training

**Full Model** चुनें, फिर **Acceleration Strategy** में **None**, **DeepSpeed** या **FSDP2** चुनें। विज़ार्ड उस विकल्प की सेटिंग दिखाएगा। अटेंशन कॉन्टेक्स्ट कई GPU में बाँटने के लिए **Context Parallel Size** को 1 से अधिक रखें।

[![पूरे मॉडल की ट्रेनिंग के लिए चुना गया FSDP2](screenshots/full-rank-strategy.png)](screenshots/full-rank-strategy.png)

#### आप कितने समय तक ट्रेन करना चाहते हैं?

आपको तय करना होगा कि आप ट्रेनिंग समय को epochs में मापना चाहते हैं या steps में। अंततः दोनों लगभग बराबर होते हैं, लेकिन कुछ लोग किसी एक को पसंद करते हैं।

<img width="508" height="475" alt="image" src="https://github.com/user-attachments/assets/dcb54279-0ce7-4c66-a9ab-4dd26f87278c" />

#### Hugging Face Hub पर अपना मॉडल साझा करना

वैकल्पिक रूप से, आप अपने अंतिम *और* intermediate checkpoints को [Hugging Face Hub](https://hf.co) पर publish कर सकते हैं, लेकिन इसके लिए एक अकाउंट चाहिए होगा - आप wizard या Publishing टैब के जरिए hub में लॉगिन कर सकते हैं। किसी भी स्थिति में, आप बाद में इसे सक्षम/अक्षम कर सकते हैं।

यदि आप मॉडल publish करना चुनते हैं, तो अगर आप अपने मॉडल को सार्वजनिक नहीं करना चाहते तो `Private repo` चुनना न भूलें।

<img width="508" height="370" alt="image" src="https://github.com/user-attachments/assets/8d2d282b-e66f-48a8-a40e-4e4ecc2d280b" />

किसी मौजूदा मॉडल का इतिहास एक कमिट में समेटने के लिए **Publishing → Repository** खोलें, पूरा आईडी जाँचें और **Super-squash history…** चुनें। पुष्टि करने के लिए पूरा आईडी टाइप करें। इससे रिमोट `main` ब्रांच का इतिहास तुरंत एक कमिट में बदल जाता है और मौजूदा फ़ाइलें बनी रहती हैं। **इस बदलाव को वापस नहीं लिया जा सकता।** साझा इंस्टॉलेशन में केवल एडमिन यह कार्रवाई कर सकते हैं।

#### Checkpoint frequency

इस उदाहरण में हर 100 स्टेप पर एक चेकपॉइंट सहेजा जाता है और सबसे हाल के पाँच रखे जाते हैं। ट्रेनिंग जारी रखने के लिए सहेजे गए चेकपॉइंट से फिर शुरू करें।

[![100 स्टेप का अंतराल और पाँच चेकपॉइंट रखने की सीमा](screenshots/checkpoint-frequency.png)](screenshots/checkpoint-frequency.png)

#### Model validations

वैलिडेशन चालू करें, एक प्रॉम्प्ट लिखें और चुनें कि कितने ट्रेनिंग स्टेप के बाद नया सैंपल बनना चाहिए। कई प्रॉम्प्ट के लिए विज़ार्ड के बाद **Validations & Output** में प्रॉम्प्ट लाइब्रेरी जोड़ें।

वैलिडेशन के दौरान कॉन्फ़िगर किए गए raw webhook पर बीच की इमेज भेजने के लिए **Stream validation previews** चालू करें और सैंपलिंग स्टेप का अंतराल चुनें। समर्थित मॉडलों में HDiT+, DeepFloyd IF, Flux, SDXL और SD3 शामिल हैं।

[![वैलिडेशन प्रॉम्प्ट और प्रीव्यू का अंतराल](screenshots/wizard-validation.png)](screenshots/wizard-validation.png)

सैंपल वाले चेकपॉइंट के लिए **Checkpoints** खोलें, उसका स्टेप चुनें और **Validation Gallery** में थंबनेल पर क्लिक करके पूरी इमेज देखें।

[![वैलिडेशन गैलरी में पहाड़ी झील का सैंपल](screenshots/checkpoint-gallery.png)](screenshots/checkpoint-gallery.png)

बाहरी स्क्रिप्ट और चेकपॉइंट सहेजने या अपलोड करने पर चलने वाले हुक के लिए [विकल्प और उदाहरण](../OPTIONS.hi.md#-validation_external_script) देखें।

??? example "प्रॉम्प्ट लाइब्रेरी में रेफ़रेंस इमेज का इस्तेमाल"

    संदर्भ इमेज स्वीकार करने वाले मॉडलों के लिए एक ही लाइब्रेरी में टेक्स्ट प्रॉम्प्ट और संपादन निर्देश रख सकते हैं। संपादन वाली प्रविष्टि में वर्कर की फ़ाइल का पथ `image_path` में दें। सापेक्ष पथ लाइब्रेरी की डायरेक्टरी से शुरू होते हैं।

    ```json
    {"landscape": "A snowy hill", "restyle": {"prompt": "Paint this in watercolor", "image_path": "images/hill.png"}}
    ```

#### Training statistics लॉग करना

मेट्रिक्स और वैलिडेशन आउटपुट को ट्रेनिंग की आउटपुट डायरेक्टरी में सहेजने के लिए **SimpleTuner (Local)** चुनें। इन्हें **Metrics → Training Runs** में देखें। आप कोई बाहरी ट्रैकर या **None** भी चुन सकते हैं।

[![लॉगिंग के लिए चुना गया SimpleTuner (Local)](screenshots/wizard-logging.png)](screenshots/wizard-logging.png)

नोट: आपका कोई भी व्यक्तिगत डेटा, training logs, captions, या डेटा कभी भी SimpleTuner प्रोजेक्ट डेवलपर्स को नहीं भेजा जाता। आपके डेटा का नियंत्रण **आपके** हाथों में है।

#### Dataset कॉन्फ़िगरेशन

मौजूदा कॉन्फ़िगरेशन रखने के लिए **Keep existing datasets** चुनें। डेटासेट विज़ार्ड खोलने के लिए **Create new dataset** चुनें।

<img width="508" height="290" alt="image" src="https://github.com/user-attachments/assets/b5a7f883-e180-4662-b84c-fff609c6b1df" />

##### Dataset Wizard

यदि आपने नया dataset बनाने का विकल्प चुना, तो आपको यह wizard दिखेगा, जो local या cloud dataset जोड़ने की प्रक्रिया बताएगा।

<img width="508" height="332" alt="image" src="https://github.com/user-attachments/assets/c523930b-563e-4b5d-b104-8e7ce4658b2c" />

डेटासेट का प्रकार और उसका स्टोरेज चुनें। ऑडियो समर्थित मॉडल के लिए **Audio Dataset** दिखता है। TAR या Parquet में इमेज शार्ड के लिए **webshart dataset** चुनें।

[![डेटासेट प्रकार और webshart सहित स्टोरेज विकल्प](screenshots/dataset-type.png)](screenshots/dataset-type.png)

साइन इन किए हुए एडमिन डेटासेट की स्टोरेज सेटिंग में **Browse Cloudflare R2 buckets** से संबंधित क्षेत्र का बकेट चुन सकते हैं।

स्थानीय डेटा के लिए **Browse directories** खोलें। खुला फ़ोल्डर लेने के लिए **Use Current** चुनें, या सबफ़ोल्डर पर क्लिक करके **Select: फ़ोल्डर-नाम** से पुष्टि करें। यहाँ **New Folder** और **Upload** भी उपलब्ध हैं।

[![स्थानीय फ़ोल्डर सूची में चुना गया portraits फ़ोल्डर](screenshots/dataset-directory.png)](screenshots/dataset-directory.png)

इसके बाद आप resolution values और cropping कॉन्फ़िगर करने के लिए guided होंगे।

जब आप captions कॉन्फ़िगर करने वाले स्टेप पर पहुँचें, तो **ध्यान से तय करें** कि कौन सा विकल्प सही है।

यदि आप सिर्फ एक trigger word उपयोग करना चाहते हैं, तो वह **Instance Prompt** विकल्प है।

<img width="1146" height="896" alt="image" src="https://github.com/user-attachments/assets/6252bf9a-5e68-41c6-8a95-906993f2f546" />

##### वैकल्पिक: अपने ब्राउज़र से dataset अपलोड करें

यदि आपकी इमेजेस और captions अभी box पर नहीं हैं, तो dataset wizard में अब **Upload** बटन **Browse directories** के पास होता है। आप यह कर सकते हैं:

- अपनी configured datasets डायरेक्टरी के नीचे एक नया subfolder बनाएं, फिर individual files या ZIP अपलोड करें (images plus .txt/.jsonl/.csv metadata स्वीकार किए जाते हैं)।
- SimpleTuner को ZIP को उस फ़ोल्डर में extract करने दें (local backends के लिए आकार सीमित; बहुत बड़े archives अस्वीकार हो जाते हैं)।
- नई अपलोड की गई फ़ोल्डर को तुरंत browser में चुनकर UI छोड़े बिना wizard जारी रखें।

##### वर्कर का डेटासेट कॉन्फ़िगरेशन संपादित करना

**Dataset** में वर्कर का नाम उसकी रीड-ओनली कॉन्फ़िगरेशन के साथ दिखता है। सर्वर पर उसकी कॉपी बनाने के लिए **Pull locally** चुनें।

[![studio-gpu की रीड-ओनली कॉन्फ़िगरेशन और Pull locally बटन](screenshots/worker-dataset-pull.png)](screenshots/worker-dataset-pull.png)

**Enable local copy** चुनें, डेटासेट संपादित करें और सहेजें। ये बदलाव अगले रन में लागू होते हैं। स्कैन सर्वर के स्टोरेज क्रेडेंशियल इस्तेमाल करता है और रिमोट ट्रेनिंग वर्कर के।

[![स्थानीय कॉपी उपलब्ध होने पर Enable local copy बटन](screenshots/worker-dataset-enable.png)](screenshots/worker-dataset-enable.png)

#### Learning rate, batch size और optimiser

ऑप्टिमाइज़र, लर्निंग रेट, बैच साइज़ और ग्रेडिएंट अक्यूमुलेशन एक साथ सेट करने के लिए प्रीसेट चुनें। हर मान खुद सेट करने के लिए **Manual configuration** चुनें।

[![प्रीसेट में लर्निंग रेट, बैच साइज़ और ग्रेडिएंट अक्यूमुलेशन](screenshots/optimizer-presets.png)](screenshots/optimizer-presets.png)

##### Multi-GPU Batch Size विचार { #multi-gpu-batch-size-considerations }

कई GPUs के साथ ट्रेनिंग करते समय, आपका डेटासेट **effective batch size** को संभाल सके यह जरूरी है:

```
effective_batch_size = train_batch_size × num_gpus × gradient_accumulation_steps
```

यदि आपका डेटासेट इससे छोटा है, तो SimpleTuner एक error देगा और विशिष्ट मार्गदर्शन दिखाएगा। आप:

- batch size घटा सकते हैं
- अपने डेटासेट कॉन्फ़िगरेशन में `repeats` मान बढ़ा सकते हैं
- Advanced settings में **Allow Dataset Oversubscription** सक्षम कर सकते हैं ताकि repeats स्वतः समायोजित हो जाएँ

डेटासेट sizing पर अधिक जानकारी के लिए [DATALOADER.md](../DATALOADER.md#multi-gpu-training-and-dataset-sizing) देखें।

#### Memory optimisation presets

**Model** खोलें और **Full Form** चुनें। **Memory Optimisation** में **Load Presets** चुनें।

[![Model टैब की मेमोरी सेटिंग में Load Presets बटन](screenshots/model-memory-section.png)](screenshots/model-memory-section.png)

अपने मॉडल के लिए प्रीसेट चुनें, **Apply to Form** दबाएँ और फिर **Save** से परिवेश सहेजें।

[![फ़ॉर्म पर लागू करने के लिए चुना गया Balanced ब्लॉक स्वैप प्रीसेट](screenshots/memory-presets.png)](screenshots/memory-presets.png)

#### Review और save

सारांश जाँचें। कोई विकल्प बदलने के लिए **Edit** चुनें और सक्रिय परिवेश पर सेटिंग लागू करने के लिए **Finish** दबाएँ।

[![विज़ार्ड का सारांश और Edit व Finish बटन](screenshots/wizard-review.png)](screenshots/wizard-review.png)

सेव की गई सेटिंग्स के लिए **Environment → Configurations** खोलें। सूची को फ़िल्टर करने के लिए **Model**, **Dataloader**, **Webhook** या **LyCORIS** चुनें। **Active** बैज बताता है कि आप किस एनवायरनमेंट को संपादित कर रहे हैं।

[![सेव की गई कॉन्फ़िगरेशन की सूची में monet-512 पर Active बैज](screenshots/training-environments.png)](screenshots/training-environments.png)

**Basic → Easy Mode** में **Dataset and checkpoints** की सेटिंग्स जाँचें। खाली सेटिंग्स के लिए Default एनवायरनमेंट के मान इस्तेमाल करने हेतु **Full Form** चुनें। फिर **Project Settings** में **Advanced** खोलकर **Use environment defaults** चालू करें।

[![Easy Mode में डेटासेट और चेकपॉइंट की सेटिंग्स और ऊपर Full Form का बटन](screenshots/basic-easy-mode.png)](screenshots/basic-easy-mode.png)

### ट्रेनिंग रन की निगरानी

पेज के नीचे **Training Events** खोलें। वर्कर के लॉग आने पर **Worker** में उसका नाम चुनें। **Training Progress** को उसके शीर्षक में दिए तीर से समेट सकते हैं।

हर **Training Progress** कार्ड के नीचे दाईं ओर **ETA** दिखाता है कि प्रशिक्षण के बाकी स्टेप पूरे होने में कितना समय लग सकता है। इसमें वैलिडेशन का समय शामिल नहीं है। ट्रेनर से पहला अनुमान मिलने पर यह **Updated** के बगल में दिखता है।

वैलिडेशन के दौरान **Training step** बताता है कि प्रशिक्षण के किस स्टेप की जाँच हो रही है। **Validation step** और प्रगति पट्टी से पता चलता है कि सैंपल बनाने का काम कितना आगे बढ़ा है।

वैलिडेशन की सूचना में पूरे हुए प्रॉम्प्ट की संख्या, कुल संख्या और समग्र प्रगति का प्रतिशत दिखता है। हर अडैप्टर रन में किसी प्रॉम्प्ट के सभी रिज़ॉल्यूशन पर सैंपल बन जाने के बाद उसे एक बार गिना जाता है। शेष समय का अनुमान हाल में पूरे हुए अधिकतम पाँच प्रॉम्प्ट के समय पर आधारित है। इसमें उसी सत्र के पिछले दौर भी शामिल हैं। पहला प्रॉम्प्ट पूरा होते ही उलटी गिनती शुरू होती है और रिज़ॉल्यूशन बदलने पर सैंपलिंग के स्टेप फिर से शुरू होने के बावजूद जारी रहती है।

[![वैलिडेशन के दौरान studio-gpu के फ़िल्टर किए गए इवेंट](screenshots/training-events-worker.png)](screenshots/training-events-worker.png)

**Training Events** में वैलिडेशन पूरा होने पर बनी इमेज खोलें। उस ट्रेनिंग स्टेप के अलग-अलग आउटपुट देखने के लिए तीरों का इस्तेमाल करें। **Step** स्लाइडर खिसकाकर उसी रन और वर्कर के उन स्टेप की तुलना करें जो अभी पैनल में मौजूद हैं। उपलब्ध होने पर व्यूअर उसी प्रॉम्प्ट और आउटपुट नंबर की इमेज दिखाता है। नए स्टेप आने पर भी आप जो इमेज देख रहे हैं वह नहीं बदलती।

हिस्ट्री की लंबाई बदलने के लिए **Settings → Configuration → Training progress** खोलें और **Validation steps to keep** सेट करें। डिफ़ॉल्ट रूप से सर्वर सभी जॉब को मिलाकर सबसे हाल के 32 स्टेप रखता है। एक ही जॉब, वर्कर और स्टेप के कई प्रॉम्प्ट एक ही स्टेप में गिने जाते हैं। सर्वर अधिकतम 500 आउटपुट इवेंट रखता है, इसलिए ज़्यादा प्रॉम्प्ट वाले रन में कम स्टेप दिख सकते हैं।

कम सीमा सहेजते ही खुले स्लाइडर से पुराने सैंपल हट जाते हैं। अगर मौजूदा स्टेप हटता है, तो व्यूअर उसी रन का कोई दूसरा उपलब्ध स्टेप दिखाता है या बंद हो जाता है। सर्वर रीस्टार्ट करने पर मेमोरी में रखी हिस्ट्री साफ़ हो जाती है। डिस्क पर सहेजी गई फ़ाइलें उपलब्ध रहती हैं।

सहेजी गई इमेज के लिए चेकपॉइंट की [वैलिडेशन गैलरी](#model-validations) खोलें। टर्मिनल में `simpletuner monitor JOB_ID` से जॉब के लॉग, वैलिडेशन आउटपुट और डेटासेट कॉन्फ़िगरेशन देखें।

### सर्वर बंद करना

कौन-से जॉब रुकेंगे यह देखने के लिए **Shutdown** चुनें। **Stop local jobs** पहले से चुना होता है। लोकल ट्रेनर चालू रखने और सर्वर रीस्टार्ट के बाद उनसे दोबारा जुड़ने के लिए इसे अनचेक करें। रिमोट ट्रेनिंग भी रोकनी हो तो **Stop worker jobs** चुनें और पुष्टि करें।

## एजेंट { #notification-agents }

- **कोडिंग टूल जोड़ें।** एडमिन के रूप में **Administration → Agents → Configuration** खोलें और **Set up an agent** चुनें। सर्वर पर इंस्टॉल किया हुआ टूल चुनें। अगर लॉगिन ज़रूरी है, तो उसी खाते से टूल में लॉगिन करें जिससे SimpleTuner चलता है। फिर **Continue → Enable agents** चुनें।

![सेटअप विज़ार्ड में Codex चुना हुआ है और Continue बटन उपलब्ध है](screenshots/agents-setup.png)

- **ट्रेनिंग के बारे में पूछें।** **Interact** खोलकर पूछें “अभी क्या ट्रेन हो रहा है?” या “सबसे हाल की वैलिडेशन इमेज देखो।” चुने हुए एनवायरनमेंट की जानकारी साझा करने के लिए **Provide extra info to agent** चालू रखें। दूसरे पेज पर काम करते समय रोबोट बटन से चैट खोल सकते हैं।

![Interact चैट में मौजूदा ट्रेनिंग के बारे में सवाल भेजने के लिए तैयार है](screenshots/agents-interact.png)

- **कोई काम अपने आप चलाएँ।** **Templates** में निर्देश देखें या नए निर्देश लिखें। डिफ़ॉल्ट रूप से अपने आप कोई रन शुरू नहीं होता। बिल्ट-इन रिपेयर टेम्पलेट चालू करने से पहले उसके निर्देश पढ़ें। वह फ़ाइलें बदल सकता है और पुल रिक्वेस्ट खोल सकता है।
- **नतीजा देखें।** **Runs → View log** खोलकर देखें कि टूल ने उस जॉब के लिए क्या किया।

टर्मिनल से चैट करने और टेम्पलेट प्रबंधित करने के लिए [एजेंट गाइड](AGENTS_GUIDE.hi.md) देखें।

## स्थानीय प्रशिक्षण मेट्रिक्स

**Metrics → Training Runs** खोलें और सूची से अपना रन चुनें। इस उदाहरण का चार्ट दिखाता है कि 100 ट्रेनिंग स्टेप में `train_loss` कैसे बदला।

जब कोई वर्कर पिछले जॉब के चेकपॉइंट से प्रशिक्षण फिर शुरू करता है, तो ड्रॉपडाउन में सभी जुड़े जॉब एक ही रन में दिखते हैं और उनकी संख्या भी दिखती है। चार्ट में चेकपॉइंट तक के मूल सैंपल और उसके बाद के नए जॉब के सैंपल दिखते हैं। शुरुआत से किया गया प्रशिक्षण अलग रन में दिखता है।

[![Alpine lake LoRA रन और ग्लोबल स्टेप के अनुसार ट्रेनिंग लॉस](screenshots/metrics-training-run.png)](screenshots/metrics-training-run.png)

ऑफ़लाइन रिपोर्ट और मेट्रिक्स API के लिए [स्थानीय ट्रेनिंग मेट्रिक्स](LOCAL_METRICS.hi.md) देखें।
