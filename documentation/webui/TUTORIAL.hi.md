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
> यह सर्वर शुरू करने और फिर WebUI में “Start Training” क्लिक करने के बराबर है, लेकिन unattended startup की अनुमति देता है।

## पहली बार सेटअप: admin अकाउंट बनाना

पहली बार लॉन्च पर, SimpleTuner आपसे एक administrator अकाउंट बनाने को कहता है। WebUI खोलते ही आपको setup स्क्रीन दिखेगी जो पहला admin user बनाने के लिए कहती है।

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

नए उपयोगकर्ताओं के लिए, configs और datasets का डिफ़ॉल्ट लोकेशन `~/.simpletuner/` होगा और सलाह है कि datasets को अधिक स्पेस वाली जगह पर ले जाएँ:

<img width="429" height="640" alt="image" src="https://github.com/user-attachments/assets/c5b3ab53-654e-4a9b-8e2d-7951f11619ef" />


#### (Multi-)GPU चयन और कॉन्फ़िगरेशन

डिफ़ॉल्ट paths कॉन्फ़िगर करने के बाद, आप multi-GPU कॉन्फ़िगरेशन वाले स्टेप पर पहुँचेंगे (NVIDIA सिस्टम पर चित्रित)

<img width="429" height="640" alt="image" src="https://github.com/user-attachments/assets/61d5a7bc-0a02-4a0a-8df0-207cce4b7bc1" />

यदि आपके पास कई GPUs हैं और आप सिर्फ दूसरे GPU का उपयोग करना चाहते हैं, तो आप यहाँ यह सेट कर सकते हैं।

> **Multi-GPU उपयोगकर्ताओं के लिए नोट:** कई GPUs के साथ ट्रेनिंग करने पर आपके डेटासेट आकार की आवश्यकताएँ अनुपातिक रूप से बढ़ती हैं। प्रभावी बैच साइज़ `train_batch_size × num_gpus × gradient_accumulation_steps` होता है। यदि आपका डेटासेट इससे छोटा है, तो आपको या तो अपने डेटासेट कॉन्फ़िगरेशन में `repeats` बढ़ाना होगा या Advanced सेटिंग्स में `--allow_dataset_oversubscription` विकल्प सक्षम करना होगा। अधिक विवरण के लिए नीचे [बैच साइज़ सेक्शन](#multi-gpu-batch-size-considerations) देखें।

#### अपना पहला training environment बनाना

यदि आपके `configs_dir` में कोई pre-existing configurations नहीं मिलीं, तो आपको **अपना पहला training environment** बनाने के लिए कहा जाएगा:

<img width="500" height="640" alt="image" src="https://github.com/user-attachments/assets/2110287a-16fd-4f87-893b-86d2a555a10f" />

**Bootstrap From Example** का उपयोग करके एक example config चुनकर शुरू करें, या यदि आप setup wizard उपयोग करना चाहते हैं तो एक वर्णनात्मक नाम दर्ज करके एक random environment बना लें।

### Training environments के बीच स्विच करना

यदि आपके पास pre-existing configuration environments थे, तो वे इस drop-down मेनू में दिखेंगे।

अन्यथा, onboarding के दौरान बनाया गया विकल्प पहले से चयनित और सक्रिय होगा।

<img width="448" height="225" alt="image" src="https://github.com/user-attachments/assets/66fef6a9-2040-47fd-b22d-918470677992" />

**Manage Configs** का उपयोग करके `Environment` टैब पर जाएँ जहाँ आपके environments, dataloader और अन्य configurations की सूची मिलती है।

### Configuration wizard

मैंने एक व्यापक setup wizard बनाने पर काफी मेहनत की है, जो आपको सबसे महत्वपूर्ण सेटिंग्स को आसानी से कॉन्फ़िगर करने में मदद करेगा।

किसी भी चरण में **Send to agent** चुनकर अपने चयन के साथ फ़्लोटिंग चैट में आगे बढ़ें। अगर कोई बातचीत या ड्राफ़्ट पहले से है, तो आप उसे रख सकते हैं या विज़ार्ड के लिए नई चैट शुरू कर सकते हैं।

<img width="470" height="358" alt="image" src="https://github.com/user-attachments/assets/e4bf1a4e-716c-4101-b753-e9e24bb42d8a" />

ऊपरी बाएँ navigation मेनू में Wizard बटन आपको selection dialogue पर ले जाएगा:

<img width="448" height="440" alt="image" src="https://github.com/user-attachments/assets/68324fa8-3ca9-45b1-b947-1e7738fd1d8c" />

फिर सभी built-in model variants प्रस्तुत किए जाते हैं। हर variant आवश्यक सेटिंग्स जैसे Attention Masking या extended token limits पहले से सक्षम करता है।

#### LoRA मॉडल विकल्प

यदि आप LoRA ट्रेन करना चाहते हैं, तो यहाँ आप model quantisation विकल्प सेट कर पाएँगे।

सामान्य तौर पर, यदि आप Stable Diffusion प्रकार का मॉडल ट्रेन नहीं कर रहे हैं, तो int8-quanto की सिफारिश की जाती है क्योंकि यह गुणवत्ता को नुकसान नहीं पहुँचाता और बड़े batch sizes की अनुमति देता है।

Cosmos2, Sana, और PixArt जैसे छोटे मॉडल्स को quantisation पसंद नहीं होता।

<img width="508" height="600" alt="image" src="https://github.com/user-attachments/assets/c2e721f2-b4da-4cd0-84fd-7ac81993e87c" />

#### Full-rank training

Full-rank training की सलाह नहीं दी जाती, क्योंकि सामान्यतः यह LoRA/LyCORIS की तुलना में समान डेटासेट के लिए बहुत अधिक समय और संसाधन लेता है।

हालाँकि, यदि आप full checkpoint ट्रेन करना चाहते हैं, तो आप यहाँ DeepSpeed ZeRO stages कॉन्फ़िगर कर सकते हैं, जो Auraflow, Flux, और बड़े मॉडल्स के लिए आवश्यक होंगे।

FSDP2 समर्थित है, लेकिन इस wizard में कॉन्फ़िगर नहीं किया जा सकता। यदि आप इसे उपयोग करना चाहते हैं तो DeepSpeed को disabled छोड़ दें और बाद में FSDP2 मैन्युअली कॉन्फ़िगर करें।

<img width="508" height="600" alt="image" src="https://github.com/user-attachments/assets/88438f1c-b0a2-4249-afd0-7878aa1abada" />


#### आप कितने समय तक ट्रेन करना चाहते हैं?

आपको तय करना होगा कि आप ट्रेनिंग समय को epochs में मापना चाहते हैं या steps में। अंततः दोनों लगभग बराबर होते हैं, लेकिन कुछ लोग किसी एक को पसंद करते हैं।

<img width="508" height="475" alt="image" src="https://github.com/user-attachments/assets/dcb54279-0ce7-4c66-a9ab-4dd26f87278c" />

#### Hugging Face Hub पर अपना मॉडल साझा करना

वैकल्पिक रूप से, आप अपने अंतिम *और* intermediate checkpoints को [Hugging Face Hub](https://hf.co) पर publish कर सकते हैं, लेकिन इसके लिए एक अकाउंट चाहिए होगा - आप wizard या Publishing टैब के जरिए hub में लॉगिन कर सकते हैं। किसी भी स्थिति में, आप बाद में इसे सक्षम/अक्षम कर सकते हैं।

यदि आप मॉडल publish करना चुनते हैं, तो अगर आप अपने मॉडल को सार्वजनिक नहीं करना चाहते तो `Private repo` चुनना न भूलें।

<img width="508" height="370" alt="image" src="https://github.com/user-attachments/assets/8d2d282b-e66f-48a8-a40e-4e4ecc2d280b" />

#### Checkpoint frequency

Training के दौरान आपका मॉडल समय-समय पर disk पर save होगा। अधिक checkpoints रखने के लिए अधिक disk space चाहिए।

Checkpoints बाद में training resume करने देते हैं, बिना सभी steps दोबारा चलाए। कुछ checkpoints रखने से आप अपने मॉडल के कई versions test कर सकते हैं और जो सबसे अच्छा काम करे उसे रख सकते हैं।

हर 10% पर checkpoint रखना recommended है, हालांकि यह इस बात पर निर्भर करता है कि आप कितने data पर train कर रहे हैं। छोटे dataset के साथ, overfitting से बचने की जांच के लिए आपको अक्सर checkpoint करना चाहिए।

बहुत बड़े datasets में लंबे checkpoint intervals बेहतर होते हैं ताकि उन्हें disk पर लिखने में समय बर्बाद न हो।

<img width="508" height="485" alt="image" src="https://github.com/user-attachments/assets/c7b1cd0b-a1b9-47ec-87f9-1ecac2e0841a" />

#### Model validations

यदि आप trainer को समय-समय पर इमेजेस जनरेट करवाना चाहते हैं, तो wizard के इस चरण पर एक single validation prompt कॉन्फ़िगर कर सकते हैं। wizard पूरा होने के बाद `Validations & Output` टैब में multiple prompt library कॉन्फ़िगर की जा सकती है।

संदर्भ इमेज स्वीकार करने वाले मॉडलों के लिए एक ही लाइब्रेरी में टेक्स्ट प्रॉम्प्ट और संपादन निर्देश रख सकते हैं। संपादन वाली प्रविष्टि में वर्कर की फ़ाइल का पथ `image_path` में दें। सापेक्ष पथ लाइब्रेरी की डायरेक्टरी से शुरू होते हैं।

```json
{"landscape": "A snowy hill", "restyle": {"prompt": "Paint this in watercolor", "image_path": "images/hill.png"}}
```

क्या आप validation को अपने स्वयं के script या सेवा में आउटसोर्स करना चाहते हैं? wizard के बाद validation टैब में **Validation Method** को `external-script` पर सेट करें और `--validation_external_script` दें। आप placeholders जैसे `{local_checkpoint_path}`, `{global_step}`, `{tracker_run_name}`, `{tracker_project_name}`, `{model_family}`, `{huggingface_path}` और किसी भी `validation_*` config मान (जैसे `validation_num_inference_steps`, `validation_guidance`, `validation_noise_scheduler`) के साथ training context पास कर सकते हैं। training को ब्लॉक किए बिना fire-and-forget के लिए `--validation_external_background` सक्षम करें।

डिस्क पर checkpoint लिखते ही hook चाहिए? हर save के तुरंत बाद script चलाने के लिए `--post_checkpoint_script` उपयोग करें (uploads शुरू होने से पहले)। यह वही placeholders स्वीकार करता है, जहाँ `{remote_checkpoint_path}` खाली रहता है।

यदि आप SimpleTuner की built-in publishing providers (या Hugging Face Hub uploads) बनाए रखना चाहते हैं लेकिन remote URL के साथ अपनी automation ट्रिगर करना चाहते हैं, तो `--post_upload_script` उपयोग करें। यह हर upload पर placeholders `{remote_checkpoint_path}`, `{local_checkpoint_path}`, `{global_step}`, `{tracker_run_name}`, `{tracker_project_name}`, `{model_family}`, `{huggingface_path}` के साथ चलती है। SimpleTuner script output कैप्चर नहीं करता—अपने tracker अपडेट्स सीधे script से emit करें।

उदाहरण hook:

```bash
--post_upload_script='/opt/hooks/notify.sh {remote_checkpoint_path} {tracker_project_name} {tracker_run_name}'
```

जहाँ `notify.sh` URL को आपके tracker web API पर पोस्ट करता है। आप इसे Slack, कस्टम dashboards, या किसी अन्य इंटीग्रेशन के लिए अनुकूलित कर सकते हैं।

Working sample: `simpletuner/examples/_shared/external-validation/replicate_post_upload.py` `{remote_checkpoint_path}`, `{model_family}`, `{model_type}`, `{lora_type}`, और `{huggingface_path}` का उपयोग करके uploads के बाद Replicate inference ट्रिगर करना दिखाता है।

Another sample: `simpletuner/examples/_shared/external-validation/wavespeed_post_upload.py` WaveSpeed API कॉल करता है और परिणाम के लिए पोल करता है, वही placeholders उपयोग करते हुए।

Flux-focused sample: `simpletuner/examples/_shared/external-validation/fal_post_upload.py` fal.ai Flux LoRA endpoint कॉल करता है; इसे `FAL_KEY` चाहिए और केवल तब चलता है जब `model_family` में `flux` शामिल हो।

Local GPU sample: `simpletuner/examples/_shared/external-validation/use_second_gpu.py` किसी दूसरे GPU (डिफ़ॉल्ट `cuda:1`) पर Flux LoRA inference चलाता है और uploads के बिना भी उपयोग किया जा सकता है।

<img width="508" height="600" alt="image" src="https://github.com/user-attachments/assets/e699ba57-526b-4f60-9e8c-0ba410761c9f" />

#### Training statistics लॉग करना

यदि आप अपनी training statistics को किसी target API पर भेजना चाहते हैं, तो SimpleTuner कई विकल्प सपोर्ट करता है।

नोट: आपका कोई भी व्यक्तिगत डेटा, training logs, captions, या डेटा कभी भी SimpleTuner प्रोजेक्ट डेवलपर्स को नहीं भेजा जाता। आपके डेटा का नियंत्रण **आपके** हाथों में है।

<img width="508" height="438" alt="image" src="https://github.com/user-attachments/assets/0f8d15c5-456f-4637-af7e-c2f5f31cb968" />

#### Dataset कॉन्फ़िगरेशन

इस चरण पर, आप तय कर सकते हैं कि किसी मौजूदा dataset को रखना है या नया configuration बनाना है (बाकी को छुए बिना) Dataset Creation Wizard के माध्यम से, जो क्लिक करने पर दिखाई देगा।

<img width="508" height="290" alt="image" src="https://github.com/user-attachments/assets/b5a7f883-e180-4662-b84c-fff609c6b1df" />

**Datasets** में वर्कर से लिया गया कॉन्फ़िग केवल पढ़ने के लिए होता है। संपादन के लिए **Pull locally** और फिर **Enable local copy** चुनें। स्कैन सर्वर के और ट्रेनिंग वर्कर के स्टोरेज क्रेडेंशियल इस्तेमाल करती है। बदलाव अगले रन पर लागू होते हैं। Cloudflare R2 के लिए साइन इन किया हुआ एडमिन **Browse Cloudflare R2 buckets** से क्षेत्र के अनुसार बकेट चुन सकता है।

##### Dataset Wizard

यदि आपने नया dataset बनाने का विकल्प चुना, तो आपको यह wizard दिखेगा, जो local या cloud dataset जोड़ने की प्रक्रिया बताएगा।

<img width="508" height="332" alt="image" src="https://github.com/user-attachments/assets/c523930b-563e-4b5d-b104-8e7ce4658b2c" />

<img width="508" height="508" alt="image" src="https://github.com/user-attachments/assets/c263f58e-fd85-437e-811a-967b94e309fd" />

लोकल dataset के लिए, आप **Browse directories** बटन का उपयोग करके dataset browser modal खोल सकते हैं।

<img width="396" height="576" alt="image" src="https://github.com/user-attachments/assets/14c51685-3559-4d16-be59-ed4b0959ca32" />

यदि आपने onboarding के दौरान datasets डायरेक्टरी सही सेट की है, तो आपको यहाँ अपनी चीज़ें दिखेंगी।

जिस डायरेक्टरी को जोड़ना है उस पर क्लिक करें, और फिर **Select Directory**।

<img width="454" height="356" alt="image" src="https://github.com/user-attachments/assets/1d482655-158a-4e3f-93b7-ef158396813c" />

इसके बाद आप resolution values और cropping कॉन्फ़िगर करने के लिए guided होंगे।

जब आप captions कॉन्फ़िगर करने वाले स्टेप पर पहुँचें, तो **ध्यान से तय करें** कि कौन सा विकल्प सही है।

यदि आप सिर्फ एक trigger word उपयोग करना चाहते हैं, तो वह **Instance Prompt** विकल्प है।

<img width="1146" height="896" alt="image" src="https://github.com/user-attachments/assets/6252bf9a-5e68-41c6-8a95-906993f2f546" />

##### वैकल्पिक: अपने ब्राउज़र से dataset अपलोड करें

यदि आपकी इमेजेस और captions अभी box पर नहीं हैं, तो dataset wizard में अब **Upload** बटन **Browse directories** के पास होता है। आप यह कर सकते हैं:

- अपनी configured datasets डायरेक्टरी के नीचे एक नया subfolder बनाएं, फिर individual files या ZIP अपलोड करें (images plus .txt/.jsonl/.csv metadata स्वीकार किए जाते हैं)।
- SimpleTuner को ZIP को उस फ़ोल्डर में extract करने दें (local backends के लिए आकार सीमित; बहुत बड़े archives अस्वीकार हो जाते हैं)।
- नई अपलोड की गई फ़ोल्डर को तुरंत browser में चुनकर UI छोड़े बिना wizard जारी रखें।

#### Learning rate, batch size और optimiser

Dataset wizard पूरा होने के बाद (या यदि आपने मौजूदा datasets रखने का विकल्प चुना), आपको optimiser/learning rate और batch size के लिए presets दिए जाएंगे।

ये केवल शुरुआती बिंदु हैं जो नए उपयोगकर्ताओं को अपनी शुरुआती ट्रेनिंग रन में बेहतर विकल्प चुनने में मदद करते हैं - अनुभवी उपयोगकर्ताओं के लिए **Manual configuration** चुनें।

**नोट**: यदि आप बाद में DeepSpeed उपयोग करने की योजना बना रहे हैं, तो यहाँ optimiser की पसंद ज्यादा मायने नहीं रखती।

##### Multi-GPU Batch Size विचार

कई GPUs के साथ ट्रेनिंग करते समय, आपका डेटासेट **effective batch size** को संभाल सके यह जरूरी है:

```
effective_batch_size = train_batch_size × num_gpus × gradient_accumulation_steps
```

यदि आपका डेटासेट इससे छोटा है, तो SimpleTuner एक error देगा और विशिष्ट मार्गदर्शन दिखाएगा। आप:
- batch size घटा सकते हैं
- अपने डेटासेट कॉन्फ़िगरेशन में `repeats` मान बढ़ा सकते हैं
- Advanced settings में **Allow Dataset Oversubscription** सक्षम कर सकते हैं ताकि repeats स्वतः समायोजित हो जाएँ

डेटासेट sizing पर अधिक जानकारी के लिए [DATALOADER.md](../DATALOADER.md#multi-gpu-training-and-dataset-sizing) देखें।

<img width="1118" height="1015" alt="image" src="https://github.com/user-attachments/assets/25d5650d-e77b-42fe-b749-06c0ec92b1e2" />

#### Memory optimisation presets

consumer हार्डवेयर पर सेटअप आसान बनाने के लिए, हर मॉडल के लिए light, balanced, या aggressive memory savings चुनने हेतु custom presets दिए गए हैं।

**Training** टैब के **Memory Optimisation** सेक्शन में आपको **Load Presets** बटन मिलेगा:

<img width="1048" height="940" alt="image" src="https://github.com/user-attachments/assets/804e84f6-7eb8-493e-95d2-a89d930bafa5" />

जिससे यह इंटरफ़ेस खुलता है:

<img width="1048" height="940" alt="image" src="https://github.com/user-attachments/assets/775aaee5-c3c0-4659-bbea-ebb39e3eb098" />


#### Review और save

यदि आप चुनी गई सभी values से खुश हैं, तो **Finish** पर क्लिक करें।

इसके बाद आपका नया environment सक्रिय रूप से selected होगा और training के लिए तैयार रहेगा!

अधिकांश मामलों में यही सभी सेटिंग्स होंगी जिनकी आपको जरूरत होती है। आप अतिरिक्त datasets जोड़ सकते हैं या अन्य सेटिंग्स बदल सकते हैं।

<img width="1096" height="1403" alt="image" src="https://github.com/user-attachments/assets/29fd0bb3-aab2-4455-9612-583ed949ce64" />

**Environment** पेज पर आपको नया कॉन्फ़िगर किया हुआ training job दिखेगा, और configuration को download या duplicate करने के बटन होंगे, यदि आप इसे template की तरह उपयोग करना चाहते हैं।

<img width="1881" height="874" alt="image" src="https://github.com/user-attachments/assets/33c0cafa-3fd8-40ee-b6fa-3704b6e698da" />

**नोट**: **Default** environment विशेष है, और इसे सामान्य training environment के रूप में उपयोग करने की सलाह नहीं है; इसकी settings को किसी भी environment में स्वचालित रूप से merge किया जा सकता है जो **Use environment defaults** विकल्प सक्षम करता है:

<img width="1521" height="991" alt="image" src="https://github.com/user-attachments/assets/9d18b0c1-608e-4ab2-be14-65b98907ec69" />

**Training Events** में वर्कर के अनुसार लॉग फ़िल्टर करें या पूरी हुई वैलिडेशन इमेज गैलरी में खोलें। सर्वर बंद करते समय **Stop local jobs** डिफ़ॉल्ट रूप से चुना होता है और **Stop worker jobs** वैकल्पिक है। लोकल ट्रेनर चालू रखने और सर्वर रीस्टार्ट के बाद उनसे फिर जुड़ने के लिए **Stop local jobs** का चयन हटाएँ।

## एजेंट { #notification-agents }

सर्वर प्रशासक के रूप में **Administration → Agents** खोलें। **Easy Mode** में **Set up an agent** चुनें, कोडिंग टूल चुनें और देखें कि सर्वर उसे ढूँढ पा रहा है या नहीं। टूल में उस खाते से साइन इन करें जिससे SimpleTuner चलता है। पुष्टि वाले चरण में दिखता है कि कौन से टेम्पलेट अपने आप शुरू हो सकते हैं। नए इंस्टॉलेशन में **Enable agents** से केवल मैन्युअल रन सक्षम होते हैं। ट्रेनिंग एनवायरनमेंट चुनने के लिए **Run for a job** और ट्रिगर सेट करने के लिए **Manage automatic runs** चुनें। **Advanced settings** में कस्टम प्रोग्राम और निर्देशों की डायरेक्टरी सहित पूरी सेटिंग मिलती है। ब्राउज़र आपकी चुनी हुई व्यू याद रखता है।

पहली बार यह पेज **Configuration** पर खुलता है। अगली बार आपका पिछला टैब खुलता है। कॉन्फ़िगर किया गया कोडिंग टूल चालू करने पर **Interact** और **Runs** उपलब्ध होते हैं। **Interact** में इंस्टॉलेशन, एनवायरनमेंट सेटअप या ट्रेनिंग पैरामीटर के बारे में पूछें। पहले संदेश से पहले टेम्पलेट चुनने पर उसके निर्देश बातचीत का संदर्भ बन जाते हैं। **Provide extra info to agent** शुरू में चालू रहता है और अगले संदेश में सक्रिय एनवायरनमेंट का नाम और डिफ़ॉल्ट से अलग सेटिंग के नाम जोड़ता है। यह संदर्भ हटाने के लिए इसे बंद करें। सहायक से कोई पैरामीटर खोजने के लिए कहें। एक ही मिलान हो तो वह अपने आप खुलता है। कई मिलान हों तो कर्सर खोज बॉक्स में जाता है, जहाँ आप कोई नतीजा चुन सकते हैं। आपके अगले संदेश के साथ सहायक को खोज का नतीजा मिलता है।

**Provide extra info to agent** चालू करके पूछें “मेरी लर्निंग रेट क्या है?” या “इसे 0.0001 करने पर क्या बदलेगा?” चैट सहेजा हुआ मान या WebUI का डिफ़ॉल्ट मान दिखाती है और उसका स्रोत बताती है। प्रीव्यू वर्तमान और प्रस्तावित मान की तुलना करता है और कोई बदलाव सहेजता नहीं है। ये टूल संख्यात्मक सेटिंग, चेकबॉक्स और तय विकल्पों का समर्थन करते हैं। एनवायरनमेंट बदलने का अनुरोध करने पर चैट ब्राउज़र का परिणाम और सक्रिय एनवायरनमेंट दिखाती है, भले ही आप बिना सहेजे बदलाव बनाए रखने के लिए अनुरोध रद्द कर दें।

सक्रिय रन देखने के लिए पूछें “अभी कौन-सा प्रशिक्षण चल रहा है?” किसी पुराने रन के लिए उसकी आईडी दें। सारांश जॉब भेजते समय सहेजी गई एनवायरनमेंट सेटिंग्स की तुलना अभी सहेजी गई सेटिंग्स से करता है। हर रैंक अपना डिवाइस और यह बताती है कि प्रशिक्षण शुरू से हुआ या किस चेकपॉइंट और स्टेप से फिर शुरू हुआ। पुराने रन या जिन रैंकों ने अभी रिपोर्ट नहीं भेजी है, उनके कुछ विवरण उपलब्ध नहीं हो सकते।

कहें “नवीनतम वैलिडेशन इमेज की समीक्षा करें” या रन आईडी और चेकपॉइंट का नाम दें। चैट एजेंट को एक शीट में अधिकतम चार क्रमांकित नमूने भेजती है। ऐसा मॉडल चुनें जो इमेज पढ़ सके। और नमूने देखने के लिए अगला पेज माँगें। रिमोट वर्कर से प्राप्त नमूनों की समीक्षा चेकपॉइंट सहेजे जाने से पहले भी हो सकती है। रिमोट चेकपॉइंट की गैलरी देखने के लिए मुख्य वर्कर का कनेक्टेड होना और गैलरी ब्राउज़िंग का समर्थन करना ज़रूरी है। **Checkpoints** में प्रीव्यू पर क्लिक करके गैलरी खोलें। आगे के नमूने देखने के लिए **Load more validation media** या व्यूअर में आगे जाने वाला तीर चुनें।

कहें “ट्रेनिंग रन JOB_ID का अगला वैलिडेशन पूरा होने के लिए 30 मिनट तक इंतज़ार करो, फिर नए नमूनों की समीक्षा करो।” एजेंट ट्रेनिंग शुरू होने, पूरी होने, विफल होने या रद्द होने का इंतज़ार कर सकता है। वह चेकपॉइंट सहेजे जाने या वैलिडेशन पूरा होने का भी इंतज़ार कर सकता है। एक बार में एक जॉब और एक इवेंट के लिए अधिकतम 24 घंटे तक इंतज़ार किया जा सकता है। इवेंट होने या समय सीमा पूरी होने पर एजेंट आगे बढ़ता है। रिमोट वर्कर से चेकपॉइंट और वैलिडेशन के इवेंट पाने के लिए सर्वर के साथ वर्कर भी अपडेट करें।

चैट के दोनों व्यू में इवेंट, जॉब आईडी और समय सीमा दिखती है। सर्वर रीस्टार्ट होने पर भी इंतज़ार की जानकारी सुरक्षित रहती है, इसलिए ब्राउज़र खुला रखना ज़रूरी नहीं है। आगे का जवाब देखने के लिए वही बातचीत फिर खोलें। लंबित इंतज़ार रोकने के लिए **Cancel wait** चुनें या नया संदेश भेजें। इंतज़ार रद्द करने से ट्रेनिंग नहीं रुकती।

ऑटोनॉमस एजेंट भी ट्रेनिंग इवेंट का इंतज़ार कर सकता है। **Runs** में **Waiting** स्थिति और इवेंट की जानकारी दिखती है। इवेंट होने या समय सीमा पूरी होने पर एजेंट उसी रन में आगे बढ़ता है। रन हिस्ट्री में नई एंट्री नहीं बनती।

मसलन, चैट में कहें “वैलिडेशन वाले एनवायरनमेंट पर स्विच करो” और एनवायरनमेंट सेलेक्टर में दिखने वाला नाम दें। उसी ब्राउज़र में चयन बदलता है। अगर आपने बदलाव सेव नहीं किए हैं, तो उन्हें हटाने से पहले ब्राउज़र पुष्टि माँगता है।

**Provide extra info to agent** चालू होने पर चैट सक्रिय एनवायरनमेंट के डेटालोडर बैकएंड का सारांश भी साझा करती है। इसमें कॉन्फ़िगर किए गए पथ और रिज़ॉल्यूशन शामिल होते हैं। स्टोरेज की एक्सेस कुंजियाँ और पासवर्ड इस सारांश से बाहर रहते हैं। चैट के दोनों व्यू में एजेंट एक ही फ़ॉर्म में कई सवाल पूछ सकता है। उदाहरण के लिए, अगर डेटासेट कहीं और ले जाया गया है तो पथ चयनकर्ता से बताए गए बैकएंड पर फ़ाइल या फ़ोल्डर चुनें। जवाबों की जाँच करके उन्हें एक साथ भेजें। आप फ़ॉर्म बंद करके एजेंट के सबसे हालिया जवाब से उसे फिर खोल सकते हैं। चयनकर्ता से WebUI सर्वर की फ़ाइलें और कॉन्फ़िगर किए गए S3-संगत बकेट के ऑब्जेक्ट देखे जा सकते हैं। अन्य बैकएंड के लिए पथ खुद दर्ज करें।

जवाब की प्रतीक्षा करते समय पूरे पेज और फ़्लोटिंग चैट, दोनों में CLI से मिली गतिविधि दिखाई देती है। बैकएंड के अनुसार आप देख सकते हैं कि एजेंट सोच रहा है, किसी टूल का इस्तेमाल कर रहा है या जवाब तैयार कर रहा है। इस दौरान आप चैट का व्यू बदल सकते हैं। कस्टम बाइनरी के लिए जवाब आने तक प्रतीक्षा का संकेत दिखता है।

Agents की सेटिंग में अपनी CLI का मॉडल आईडी भरें या डिफ़ॉल्ट मॉडल इस्तेमाल करने के लिए इसे खाली छोड़ें। कस्टम कमांड में मॉडल आईडी भेजने के लिए आर्ग्युमेंट में `{model}` जोड़ें। **Context settings** से तय करें कि Interact हर बार कितना इनपुट भेजे। मॉडल की सीमा पता होने पर SimpleTuner उसे लागू करता है और जगह का अनुमान लगाते समय अतिरिक्त गुंजाइश रखता है। जगह कम होने पर पुराने सवाल-जवाब चैट में बने रहते हैं लेकिन अगले अनुरोध में नहीं भेजे जाते। अगर निर्देश और सबसे नया संदेश ही सीमा से बड़े हैं, तो संदेश छोटा करें या सीमा बढ़ाएँ। हर बार CLI का नया सत्र शुरू होता है। Codex (Ollama के साथ भी) और Claude सत्र सहेजना बंद रखते हैं। Gemini, OpenCode और कस्टम कमांड स्थानीय रिकॉर्ड रख सकते हैं।

दूसरे पेज पर काम करते हुए चैट करने के लिए Training Events पैनल के ऊपर गोल रोबोट बटन (**Chat with agent**) चुनें। शुरुआती सेटअप से पहले यह Agents की सेटिंग खोलता है। सेटअप के बाद डिफ़ॉल्ट रूप से एक फ़्लोटिंग चैट खुलती है। विंडो को खिसकाने के लिए उसका शीर्षक खींचें, उसका आकार बदलें या उसे सामग्री क्षेत्र के दाएँ किनारे पर लगाने के लिए डॉक बटन दबाएँ। **View in Interact interface** उसी बातचीत को पूरे Agents पेज पर खोलता है। Easy Mode में **Hide chat button** या **Show chat button** चुनें। **Advanced settings** में आप बटन से सीधे Interact भी खोल सकते हैं। उसी ब्राउज़र टैब को रीफ़्रेश करने पर सक्रिय बातचीत और चैट विंडो की स्थिति बहाल हो जाती है। विंडो खुली थी या बंद, किनारे पर थी या तैरती हुई, उसकी जगह और आकार भी याद रहते हैं। उस खाते का अनभेजा ड्राफ़्ट और चुना हुआ टेम्पलेट भी उसी टैब में सुरक्षित रहते हैं। संकीर्ण विंडो में चैट को नीचे दाएँ कोने में छोटी विंडो में रखने के लिए **Float Agent chat** चुनें। फिर से पूरी चौड़ाई इस्तेमाल करने के लिए **Expand Agent chat** चुनें।

हाल की बातचीत फिर से खोलने के लिए Interact या फ़्लोटिंग विंडो में **Chats** चुनें। Interact की सूची में चैट के पास वाला पॉप-आउट आइकन उसे सीधे फ़्लोटिंग विंडो में खोलता है। मौजूदा चैट का नाम बदलने के लिए उसके नाम के पास पेंसिल चुनें। नया नाम दोनों जगह दिखेगा। सूची में आपके खाते की पिछले 24 घंटे की सहेजी गई बातचीत दिखती है।

किसी संदेश का पाठ बदलने और उसके बाद की बातचीत बनाए रखने के लिए उसके पास पेंसिल चुनें। बाद की बातचीत हटाने के लिए **Rewind to this message** चुनकर पुष्टि करें। अगली बारी में सहेजे गए इतिहास का उपयोग होगा। पीछे लौटने से केवल चैट बदलती है। एजेंट पहले ही जिन फ़ाइलों को बदल चुका है या जिन कार्यों को पूरा कर चुका है, वे वैसे ही रहते हैं।

Ollama के लिए सर्वर की सूची से कोई उपलब्ध मॉडल चुनें। एजेंट सक्षम करने के बाद **Manage automatic runs** में पहले से दिया गया मरम्मत नियम चालू करें और चुनें कि कितनी विफलताओं के बाद मरम्मत शुरू हो। कस्टम इवेंट और प्रॉम्प्ट **Templates** में संपादित किए जा सकते हैं।

Codex, Claude, Gemini और OpenCode अपनी टूल और अनुमोदन सेटिंग इस्तेमाल करते हैं। Ollama विकल्प के लिए चलता हुआ स्थानीय Ollama मॉडल और कोडिंग टूल देने वाली Codex CLI चाहिए। मॉडल चुनना वैकल्पिक है। कस्टम बैकएंड में कोई एक्ज़ीक्यूटेबल और `{template}` वाले आर्ग्युमेंट दें। `{model}` और `{workspace}` भी उपलब्ध हैं। फ़ाइल, शेल, नेटवर्क और प्रकाशन की अनुमतियाँ जाँचें। एजेंट सर्वर यूज़र के रूप में चलता है और वर्कस्पेस में बदलाव कर सकता है।

**Instruction directories** में सर्वर पर मौजूद डायरेक्टरियाँ कोलन से अलग करके दें, जैसे `instructions:team-instructions`। रन उन डायरेक्टरियों और वर्कस्पेस की रूट में सीधे मौजूद `AGENTS.md` और `CLAUDE.md` फ़ाइलें दिखाता है। **Installation and workspace** में पैकेज का स्थान और शुरू होने की डायरेक्टरी देखें। सोर्स और एडिटेबल इंस्टॉल चेकआउट से शुरू होते हैं, जबकि इंस्टॉल किया हुआ पैकेज अपनी डायरेक्टरी से शुरू होता है। फ़िक्स या पुल रिक्वेस्ट के लिए सही वर्शन का सोर्स चेकआउट इस्तेमाल करें। **Trusted frontend URL** को स्थानीय सर्वर के लिए खाली छोड़ें या विश्वसनीय HTTPS ओरिजिन या स्थानीय HTTP ओरिजिन दें।

**Templates** में जाँच के लिए प्रॉम्प्ट लिखें, उसका विवरण दें और **Built-in** या **Custom** चुनें। **Run manually** में नाम से ट्रेनिंग एनवायरनमेंट चुनें। अगर उसमें कई रन हैं, तो एक रन चुनें। शुरू करने से पहले **Template contents** खोलकर विवरण और प्रॉम्प्ट पढ़ें। मैन्युअल रन इवेंट की सीमा पर निर्भर नहीं है, लेकिन एजेंट चलाने की वैश्विक सेटिंग चालू होनी चाहिए। प्रॉम्प्ट वेरिएबल हैं `{job_id}`, `{config_name}`, `{provider}`, `{status}`, `{worker_ids}`, `{event}`, `{run_id}`, `{api_url}`, `{install_kind}`, `{install_version}`, `{install_revision}`, `{package_path}`, `{workspace}` और `{instruction_files}`।

> {instruction_files} पढ़ें। {api_url} पर जॉब {job_id} के लॉग देखें। विफलता का सार और एक टेस्ट का सुझाव दें। फ़ाइलें न बदलें, कुछ प्रकाशित या रीस्टार्ट न करें और जॉब दोबारा न चलाएँ।

स्वचालित रन के लिए टेम्पलेट के ट्रिगर सक्षम करके इवेंट चुनें। हर टेम्पलेट, जॉब के मालिक, प्रदाता और ट्रेनिंग कॉन्फ़िगरेशन के लिए चुने गए इवेंट की गिनती अलग होती है। किसी जॉब का वही इवेंट ज़्यादा से ज़्यादा एक बार गिना जाता है। कॉन्फ़िगरेशन नाम न होने पर जॉब ID गिनती को अलग करती है। `job.failed` की सीमा 2 होने पर उसी समूह की दूसरी, चौथी और बाद की सम संख्या वाली विफलताओं पर रन शुरू होता है। `job.completed` चुना न गया हो, तब भी वह विफलता की गिनती रीसेट करता है। रीट्राई अपने आप एजेंट नहीं चलाते। **Runs → View run** में जॉब ID, रन ID, ट्रिगर, समय, नतीजा और CLI आउटपुट का अंतिम भाग दिखता है। प्रगति देखने के लिए रिफ़्रेश करें।

SimpleTuner हर टेम्पलेट के अंत में परिणाम के लिए एक जैसे निर्देश जोड़ता है। मरम्मत तभी सफल है जब नया रन मूल विफलता के बिंदु से आगे जाते हुए दिखे। एजेंट को पूरी ट्रेनिंग खत्म होने की प्रतीक्षा नहीं करनी है। **Runs** में एजेंट के प्रयास की संख्या, परिणाम और रिपोर्ट की गई पुल रिक्वेस्ट या कमिट दिखते हैं। सबसे हाल की अपठित विफलता या रुका हुआ रन **Runs** टैब पर चेतावनी दिखाता है। उस रन का विवरण खोलने से वह विफलता सभी प्रशासकों के लिए पढ़ी हुई मानी जाती है। सूची रीफ़्रेश करने से ऐसा नहीं होता। उसी ट्रेनिंग जॉब के अगले प्रयास को पिछली हस्तांतरण टिप्पणी (`last_context`) और उपलब्ध संदर्भ मिलते हैं। टिप्पणी संक्षिप्त रखें और रिपॉज़िटरी के सापेक्ष पथ दें। कस्टम CLI जोड़े गए निर्देशों के अनुसार अंतिम JSON रिपोर्ट मानक आउटपुट में लिखे। केवल शून्य एग्ज़िट कोड सफलता नहीं है।

**Run history** में एनवायरनमेंट और एजेंट रन बनाने का समय दिखता है। **View run** में सत्र का आउटपुट पेजों में दिखता है। CLI संदेशों को JSON में लपेट दे, तब भी उनके पंक्ति-विराम बने रहते हैं।

**Runs → View log** में सत्र का पूरा आउटपुट उसी क्रम में दिखता है, जिसमें सादा टेक्स्ट और मूल JSON दोनों शामिल हैं। पहचाने गए क्रेडेंशियल छिपाए जाते हैं। लंबे लॉग के लिए पेज नियंत्रण इस्तेमाल करें और नया आउटपुट देखने के लिए **Refresh log** चुनें। **Configuration → Advanced settings** में तय करें कि कितने अलग-अलग ट्रेनिंग जॉब के लॉग रखे जाएँ (डिफ़ॉल्ट 20)। हर जॉब को उसके सबसे हाल में शुरू हुए एजेंट सत्र के आधार पर गिना जाता है। समय सीमा पूरी होने पर पूरे लॉग हटते हैं, रन इतिहास नहीं। इस सुविधा से पुराने रन में केवल **View run** का आउटपुट उपलब्ध है।

टेम्पलेट निष्क्रिय करने पर कतार में उसके स्वचालित रन रद्द हो जाते हैं। टेम्पलेट हटाने पर कतार के मैन्युअल रन भी रद्द हो जाते हैं। इतिहास हर रन के लिए दर्ज टेम्पलेट का नाम बनाए रखता है।

एजेंट रन को थोड़े समय के लिए SimpleTuner क्रेडेंशियल मिलता है। वह केवल संबंधित जॉब और उसके लॉग, इस रन से बने रीट्राई, और चुने गए वर्करों के अपडेट, रिविज़न जाँच और शेड्यूलिंग दोबारा चालू करने के लिए है। इससे सामान्य एडमिन API एक्सेस नहीं मिलता। इस क्रेडेंशियल से सक्रिय जॉब रोके बिना ऑर्केस्ट्रेटर शटडाउन भी माँगा जा सकता है। रिपेयर टेम्पलेट पहले यह जाँचने के लिए कहता है कि कोई सुपरवाइज़र सेवा फिर से शुरू करेगा। API का दायरा CLI की फ़ाइल सिस्टम या GitHub अनुमतियों को नहीं बदलता। **Repair a failed training job** को सक्षम करने से पहले पढ़ें। वह सर्वर के `gh` से पुल रिक्वेस्ट प्रकाशित करने के लिए कहता है।

रिपेयर के लिए प्रत्येक [स्थायी वर्कर](. **Readable events** पहचाने गए JSON इवेंट का सार दिखाता है और उनके विवरण खोलने देता है। **Raw output** मूल टेक्स्ट दिखाता है। ./experimental/server/WORKERS.md#update-a-workers-source) के अपने साफ़ चेकआउट पर अपडेट सक्षम करें। ब्रांच और पूरा कमिट SHA दें। शेड्यूलिंग फिर चालू करने से पहले पुष्टि करें कि सभी मूल वर्कर नए सेशन में उसी SHA के साथ जुड़े हैं। रीट्राई वर्करों और उनके रैंक का क्रम बनाए रखता है और नई आउटपुट डायरेक्टरी इस्तेमाल करता है। लॉन्च रिकॉर्ड और पुष्टि योग्य डेटासेट कॉन्फ़िगरेशन आवश्यक हैं। `latest` जैसे अस्पष्ट चेकपॉइंट अस्वीकार होते हैं। निश्चित स्थानीय चेकपॉइंट का मूल पथ मौजूद होना चाहिए, लेकिन उसकी फ़ाइलों की सामग्री की जाँच नहीं होती। लौटाई गई जॉब ID से रीट्राई देखें और एजेंट रन ID को आइडेम्पोटेंसी कुंजी के रूप में इस्तेमाल करें।

```bash
simpletuner jobs retry "$JOB_ID" --require-revision "$FIX_SHA" --idempotency-key "$RUN_ID" --format json
```

### कमांड लाइन से एजेंट का उपयोग

CLI चालू SimpleTuner सर्वर से जुड़ती है। डिफ़ॉल्ट पता `http://localhost:8001` है। रिमोट सर्वर के लिए `SIMPLETUNER_HOST` और `SIMPLETUNER_PORT` सेट करें। HTTPS के लिए `SIMPLETUNER_SSL_ENABLED=true` सेट करें और एडमिन API कुंजी `SIMPLETUNER_API_KEY` में दें।

`config set` केवल बताई गई सेटिंग बदलता है। सर्वर के Ollama मॉडल देखने के लिए `config models` और चैट लॉन्चर की सेटिंग देखने या बदलने के लिए `config launcher` इस्तेमाल करें। `templates create` और `templates update` में मेटाडेटा फ़्लैग के साथ UTF-8 प्रॉम्प्ट फ़ाइल या `templates export` से मिली JSON फ़ाइल दें। केवल प्रॉम्प्ट बदलने पर बाकी फ़ील्ड बनी रहती हैं। स्वचालित इवेंट और विफलता की सीमा सेट करने के लिए `templates triggers` इस्तेमाल करें।

```bash
simpletuner agents config show
simpletuner agents config set --backend codex --enabled
simpletuner agents templates create diagnosis.txt --name Diagnosis
simpletuner agents templates list
```

`templates render` सेव किए गए टेम्पलेट में सर्वर का संदर्भ भरता है और परिणाम दर्ज करने के निर्देश जोड़ता है। यह कोई एजेंट शुरू नहीं करता, कोई रन नहीं बनाता और एजेंट सक्षम होना ज़रूरी नहीं है। `--job` के बिना किसी खास जॉब का संदर्भ शामिल नहीं होता। यह फ़्लैग देने पर उसी एनवायरनमेंट की जॉब चुनें। बने हुए प्रॉम्प्ट में सर्वर पाथ हो सकते हैं। वास्तविक रन के लिए `runs start` इस्तेमाल करें। उसका विवरण `runs show` और उपलब्ध लॉग `runs log` से देखें। किसी विफलता को देखा हुआ चिह्नित करने के लिए `runs show` का `failure_version`, `runs acknowledge ID --version VERSION` में दें।

```bash
simpletuner agents templates render "$TEMPLATE_ID" --env my-environment
simpletuner agents runs jobs --env my-environment
simpletuner agents runs start --template "$TEMPLATE_ID" --job "$JOB_ID"
simpletuner agents runs show "$RUN_ID"
```

इंटरैक्टिव चैट खोलने के लिए टर्मिनल में `simpletuner agents interact` चलाएँ। एक संदेश के लिए `--prompt` या `--stdin` और ऑटोमेशन के लिए `--json` इस्तेमाल करें। बातचीत जारी रखने के लिए `--session`, संदेशों के इंडेक्स देखने के लिए `--history` और किसी इवेंट की प्रतीक्षा संभालने के लिए `--wait` या `--cancel-wait` इस्तेमाल करें। `--env` उस बारी का ट्रेनिंग एनवायरनमेंट चुनता है और `--include-datasets` डेटासेट का संदर्भ जोड़ता है।

```bash
simpletuner agents interact --env my-environment --prompt "What is my learning rate?" --json
simpletuner agents interact --sessions
simpletuner agents interact --session "$SESSION_ID" --history
```

टर्मिनल चैट में कमांड देखने के लिए `/help`, फ़ॉर्म भरने के लिए `/fill` और चैट के लिए सुझाया गया एनवायरनमेंट स्वीकार करने के लिए `/switch` इस्तेमाल करें। इससे WebUI का एनवायरनमेंट नहीं बदलता।

## स्थानीय प्रशिक्षण मेट्रिक्स

Logging platform में **SimpleTuner (Local)** चुनें और **Metrics → Training Runs** खोलें। Files, offline report, compression और API के लिए [स्थानीय मेट्रिक्स](LOCAL_METRICS.md) देखें।
