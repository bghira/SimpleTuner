# Worker Orchestration

SimpleTuner का worker orchestration आपको कई GPU मशीनों पर training jobs वितरित करने देता है। Workers एक central orchestrator के साथ रजिस्टर होते हैं, real-time में job dispatch events प्राप्त करते हैं, और status वापस रिपोर्ट करते हैं।

## ओवरव्यू

Orchestrator/worker आर्किटेक्चर सक्षम करता है:

- **Distributed training** - GPUs वाली किसी भी मशीन पर jobs चलाना, कहीं भी
- **Auto-discovery** - Workers अपनी GPU क्षमताएँ स्वचालित रूप से रजिस्टर करते हैं
- **Real-time dispatch** - SSE (Server-Sent Events) के जरिए jobs dispatch होते हैं
- **Mixed fleet** - cloud-launched ephemeral workers को persistent on-prem मशीनों के साथ मिलाएं
- **Fault tolerance** - orphaned jobs स्वचालित रूप से requeue हो जाते हैं

## Worker प्रकार

| Type | Lifecycle | Use Case |
|------|-----------|----------|
| **Ephemeral** | Job पूरा होने के बाद shutdown | Cloud spot instances (RunPod, Vast.ai) |
| **Persistent** | Jobs के बीच online रहता है | On-prem GPUs, reserved instances |
| **Peer** | चल रहे जॉब से जुड़ा | बाहर से शुरू किए गए वितरित रन के दूसरे नोड की निगरानी |

## Quick Start

### 1. Orchestrator शुरू करें

अपने central machine पर SimpleTuner server चलाएँ:

```bash
simpletuner server --host 0.0.0.0 --port 8001
```

Production के लिए SSL सक्षम करें:

```bash
simpletuner server --host 0.0.0.0 --port 8001 --ssl
```

**वैकल्पिक सार्वजनिक होस्टनाम।** **Manage Users** में व्यवस्थापक खाता बनाकर साइन इन करें। Remote Access में Homebrew या APT से `cloudflared` इंस्टॉल करें या मैन्युअल इंस्टॉलेशन लिंक खोलें। **GPU Workers → Remote access** में Cloudflare का प्रोविज़निंग टोकन डालें और **Find zones and check access** चुनें। DNS ज़ोन चुनें, एक अप्रयुक्त होस्टनाम डालें और कनेक्ट करें। टोकन को लक्ष्य खाते और ज़ोन तक सीमित रखें और Cloudflare Tunnel Edit तथा DNS Edit अनुमतियाँ दें। कनेक्टर टोकन क्रेडेंशियल वॉल्ट में एन्क्रिप्ट करके रखा जाता है। प्रोविज़निंग टोकन सहेजना वैकल्पिक है।

**Create a scoped token** लिंक R2 बकेट, Access ऐप्लिकेशन, mTLS प्रमाणपत्र, खाते की सदस्यताएँ और Logpush जॉब सूचीबद्ध करने की वैकल्पिक अनुमतियाँ भी पहले से चुनता है। Cloudflare को Logpush जॉब की सूची दिखाने के लिए भी Logs Edit अनुमति चाहिए। अगर आपको यह जाँच नहीं चाहिए, तो टोकन बनाते समय यह अनुमति हटा दें।

कनेक्ट होने पर फ़ोन से सार्वजनिक WebUI खोलें या नए वर्कर के पंजीकरण का कमांड कॉपी करें। यह URL WebUI और वर्कर API के लिए है, जिसमें इवेंट स्ट्रीम भी शामिल है। वितरित प्रशिक्षण GPU होस्ट के बीच के नेटवर्क का उपयोग करता रहता है। डिस्कनेक्ट करने पर स्थानीय कनेक्टर बंद हो जाता है। अगली बार के लिए टनल और DNS रिकॉर्ड बने रहते हैं।

**Check remote access** में **Check Access and routes** ब्राउज़र लॉगिन और वर्कर स्ट्रीम पर Cloudflare Access का कवरेज दिखाता है। **Run connector diagnostics** टनल और लोकल ओरिजिन की जाँच करता है।

### 2. Worker Token बनाएँ

**Web UI के जरिए:** GPU Workers → Add Worker → Create Worker

**API के जरिए:**

```bash
curl -s -X POST http://localhost:8001/api/admin/workers \
  -H "Authorization: Bearer $ADMIN_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "gpu-worker-1",
    "worker_type": "persistent",
    "labels": {"location": "datacenter-a", "gpu_type": "a100"}
  }'
```

Response में token मिलता है (केवल एक बार दिखाया जाता है):

```json
{
  "worker_id": "w_abc123",
  "token": "wt_xxxxxxxxxxxx",
  "connection_command": "simpletuner worker --orchestrator-url https://orchestrator.example.com:8001 --worker-token wt_xxxxxxxxxxxx"
}
```

### एजेंट चैट से पंजीकरण { #chat-enrollment }

दोनों होस्ट पर फ़ाइल से पंजीकरण का समर्थन करने वाला संस्करण इंस्टॉल करें। टिकट को निजी फ़ाइल (मोड `0600`) के रूप में वर्कर की लिखने योग्य डायरेक्टरी में भेजें। डैशबोर्ड के पहुँच योग्य HTTPS पते या लूपबैक HTTP पते तक SSH टनल का उपयोग करें। पंजीकरण के बाद फ़ाइल वर्कर पर रखें और रीस्टार्ट पर वही कमांड चलाएँ। अप्रयुक्त टिकट की अवधि बीतने पर चैट में नया टिकट माँगें।

```bash
simpletuner worker --orchestrator-url https://panel.example.com --worker-token-file ./worker.credential
```

### 3. Worker शुरू करें

GPU मशीन पर:

```bash
simpletuner worker \
  --orchestrator-url https://orchestrator.example.com:8001 \
  --worker-token wt_xxxxxxxxxxxx \
  --name gpu-worker-1 \
  --persistent
```

या environment variables के जरिए:

```bash
export SIMPLETUNER_ORCHESTRATOR_URL=https://orchestrator.example.com:8001
export SIMPLETUNER_WORKER_TOKEN=wt_xxxxxxxxxxxx
export SIMPLETUNER_WORKER_NAME=gpu-worker-1
export SIMPLETUNER_WORKER_PERSISTENT=true

simpletuner worker
```

Worker निम्न करेगा:

1. Orchestrator से कनेक्ट
2. GPU क्षमताएँ रिपोर्ट (auto-detected)
3. Job dispatch loop में प्रवेश
4. हर 30 सेकंड में heartbeats भेजना

### 4. Workers को jobs भेजें

ट्रेनर में परिवेश चुनकर **Run** दबाएँ। केवल इस रन के लिए होस्ट बदलने हों तो **Change workers for this run** चुनें, रैंक के क्रम में होस्ट चुनें और **Run on selected workers** दबाएँ।

**API के जरिए:**

```bash
curl -s -X POST http://localhost:8001/api/queue/submit \
  -H "Content-Type: application/json" \
  -d '{
    "config_name": "my-training-config",
    "target": "worker"
  }'
```

Target विकल्प:

| Target | Behavior |
|--------|----------|
| `worker` | केवल remote workers पर dispatch |
| `local` | orchestrator के GPUs पर चलाएँ |
| `auto` | यदि worker उपलब्ध हो तो उसे प्राथमिकता दें, अन्यथा local पर fallback |

## CLI Reference

```
simpletuner worker [OPTIONS]

OPTIONS:
  --orchestrator-url URL   Orchestrator panel URL (या SIMPLETUNER_ORCHESTRATOR_URL)
  --worker-token TOKEN     Authentication token (या SIMPLETUNER_WORKER_TOKEN)
  --name NAME              Worker name (default: hostname)
  --persistent             Jobs के बीच online रहें (default: ephemeral)
  --max-lifetime DURATION  इतनी अवधि के बाद चेकपॉइंट और ड्रेन (इसके साथ --persistent भी लागू होता है)
  -v, --verbose            Debug logging सक्षम करें
```

### Ephemeral बनाम Persistent मोड

**Ephemeral (default):**
- ट्रेनिंग के बाद worker कतार की जाँच करता है। अगर उसके लिए कोई job लंबित नहीं है, तो वह बंद हो जाता है।
- प्रति मिनट बिलिंग वाले cloud spot instances के लिए आदर्श
- Orchestrator offline ephemeral workers को 1 घंटे के बाद साफ़ करता है

**Persistent (`--persistent`):**
- Worker नए jobs का इंतजार करते हुए online रहता है
- कनेक्शन drop होने पर स्वतः reconnect करता है
- On-prem GPUs या reserved instances के लिए उपयोग करें

### वर्कर के निर्धारित रीस्टार्ट { #scheduled-worker-restarts }

अगर आपका सुपरवाइज़र GPU होस्ट को हर छह घंटे में रीस्टार्ट करता है, तो वर्कर को `--max-lifetime 5.9h` के साथ शुरू करें। यह अवधि वर्कर प्रक्रिया शुरू होने से गिनी जाती है, उसके आख़िरी कनेक्शन से नहीं। इसके साथ `--persistent` भी लागू होता है। SimpleTuner होस्ट को रीस्टार्ट नहीं करता।

ट्रेनिंग जॉब की पब्लिशिंग सेटिंग में ठीक एक बाहरी S3-संगत डेस्टिनेशन कॉन्फ़िगर करें। समय पूरा होने पर वर्कर नई जॉब लेना बंद करता है और अगले ट्रेनिंग स्टेप के पूरा होने पर चेकपॉइंट माँगता है। मैनिफ़ेस्ट और चेकपॉइंट फ़ाइलें अपलोड होने के बाद ही ट्रेनिंग रुकती है। सुपरवाइज़र के वर्कर को रोकने से पहले अपलोड के लिए पर्याप्त समय रखें। उसी वर्कर क्रेडेंशियल और GPU चयन के साथ नई प्रक्रिया शुरू होने पर वही जॉब मूल डेटासेट कॉन्फ़िगरेशन के साथ चेकपॉइंट से जारी रहती है। सत्यापित चेकपॉइंट न मिलने पर जॉब शुरू से चलने के बजाय विफल हो जाती है।

इसे एक वर्कर वाली जॉब के लिए इस्तेमाल करें। उस होस्ट पर कई GPU हो सकते हैं। एक से अधिक वर्कर के रीस्टार्ट का समन्वय नहीं होता।

## Worker Lifecycle

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  CONNECTING │ ──▶ │    IDLE     │ ──▶ │    BUSY     │
└─────────────┘     └─────────────┘     └─────────────┘
                           │                   │
                           │                   │
                           ▼                   ▼
                    ┌─────────────┐     ┌─────────────┐
                    │  DRAINING   │     │   OFFLINE   │
                    └─────────────┘     └─────────────┘
```

| Status | Description |
|--------|-------------|
| `CONNECTING` | Worker कनेक्शन स्थापित कर रहा है |
| `IDLE` | Jobs प्राप्त करने के लिए तैयार |
| `BUSY` | वर्तमान में job चला रहा है |
| `DRAINING` | ऑर्केस्ट्रेटर ने worker को draining के रूप में चिह्नित किया है |
| `OFFLINE` | Disconnected (heartbeat timeout) |

## Health Monitoring

Orchestrator worker health मॉनिटर करता है:

- **Heartbeat interval:** 30 seconds (worker → orchestrator)
- **Timeout threshold:** सामान्य स्थिति में हार्टबीट न मिलने पर 120 सेकंड, या जॉब चला रहे स्थायी वर्कर के लिए 20 मिनट
- **Health check loop:** Orchestrator पर हर 60 सेकंड में चलता है

### Failures को संभालना

**Job के दौरान worker offline हो जाए:**

दोबारा जुड़ने की समय-सीमा आखिरी हार्टबीट से शुरू होती है। अगर ऑर्केस्ट्रेटर उसके बाद सस्पेंड से लौटता है या फिर से शुरू होता है, तो समय-सीमा उस बाद के समय से शुरू होती है। इस दौरान जॉब उसी वर्कर को असाइन रहता है। ट्रेनिंग विफल होने की सूचना मिलने पर उसे तुरंत संभाला जाता है। एकल वर्कर के ऑफ़लाइन होने पर उसका जॉब डिफ़ॉल्ट रूप से एक बार फिर कतार में लग सकता है। अगर वही वर्कर अभी भी ट्रेनिंग कर रहा है और लंबित जॉब उसी को असाइन है, तो वह लौटकर जॉब पुनः संभाल सकता है। प्रबंधित मल्टी-नोड ग्रुप में ट्रेनिंग के दौरान एक सदस्य ऑफ़लाइन होने पर जॉब विफल होता है और बाकी वर्कर को रद्द करने का अनुरोध मिलता है।

**Orchestrator restart:**

1. Workers अपने आप reconnect करते हैं
2. Workers in-progress jobs रिपोर्ट करते हैं
3. Orchestrator state reconcile करता है और resume करता है

## GPU Matching

Workers रजिस्ट्रेशन पर अपनी GPU क्षमताएँ रिपोर्ट करते हैं:

```json
{
  "name": "gpu-worker-1",
  "gpu_info": {
    "count": 2,
    "name": "NVIDIA A100-SXM4-80GB",
    "vram_gb": 80,
    "accelerator": "cuda"
  }
}
```

Jobs GPU आवश्यकताएँ निर्दिष्ट कर सकते हैं:

```bash
curl -s -X POST http://localhost:8001/api/queue/submit \
  -H "Content-Type: application/json" \
  -d '{
    "config_name": "my-config",
    "target": "worker",
    "worker_labels": {"gpu_type": "a100*"}
  }'
```

Scheduler jobs को workers से निम्न आधार पर match करता है:

1. GPU count requirements
2. Label matching (glob patterns समर्थित)
3. Worker availability (IDLE status)

## कई वर्कर पर एक जॉब चलाएँ

समूह सहेजने के लिए परिवेश में **Hardware** खोलें। परिचय दिखे तो उसे बंद करें, फिर **Worker selection & multi-node setup** का उपयोग करें। होस्ट चुनें, **Move up** और **Move down** से रैंक तय करें, डेटा और साझा आउटपुट के पथ जाँचें और **Save** दबाएँ। **Run** सहेजे गए होस्ट का उपयोग करता है। **Change workers for this run** केवल एक रन के लिए चयन बदलता है। व्यस्त होस्ट के लिए पूरा समूह प्रतीक्षा करता है। अनुपलब्ध होस्ट को फिर से जोड़ें या बदलें। स्थानीय प्रतियों में समूह बना रहता है और निर्यात में वर्कर आईडी शामिल नहीं होतीं।

वर्कर के नाम, ID, पते, GPU, प्रदाता, स्थिति या आउटपुट स्थान के आधार पर सूची फ़िल्टर करें। नतीजे सीमित करने के लिए `H200 busy` जैसे कई शब्द एक साथ लिखें। फ़िल्टर से छिपे वर्कर का चयन और रैंक बना रहता है। Vast.ai के ऑन-डिमांड वर्कर पर अकेले ट्रेनिंग चलाने के लिए **Run** चुनें। यह जाँचने के लिए कि वर्कर समूह में शामिल हो सकता है या नहीं, उसे कनेक्ट करें और **Refresh** पर क्लिक करें।

डिफ़ॉल्ट रूप से वर्कर अपने डेटासेट पथ इस्तेमाल करते हैं। छोटे स्थानीय डेटासेट के लिए **Review worker launch** में **Local datasets → Copy from this server** चुनें। प्रति वर्कर आकार देखें और तय करें कि ट्रेनिंग के बाद फ़ाइलें कितने घंटे या दिन रखनी हैं। डिफ़ॉल्ट अवधि एक दिन है। हर नियुक्त वर्कर मीडिया और उससे जुड़ी `.txt` और `.caption` फ़ाइलें डाउनलोड करता है। अन्य पथ पहले से उपलब्ध होने चाहिए। **Test datasets** अब भी मूल पथ जाँचता है।

अपने वर्कर पर अपडेट किए गए एजेंट और सर्वर की निर्धारित डेटासेट डायरेक्टरी के अंदर दिखने वाले सबफ़ोल्डर इस्तेमाल करें। अधूरा स्कैन या सिम्बॉलिक लिंक होने पर कॉपी नहीं बनती। सभी वर्कर का डाउनलोड पूरा होने तक स्रोत न बदलें। दोबारा इस्तेमाल करने पर समय फिर से शुरू होता है। इस्तेमाल में मौजूद कॉपी सुरक्षित रहती हैं। ऑफ़लाइन एजेंट दोबारा कनेक्ट होने पर समय सीमा पार कर चुकी कॉपी हटाते हैं। किराए का इंस्टेंस हटाने पर उसकी कॉपी पहले भी मिट सकती है।

ट्रेनिंग से पहले डेटासेट जाँचने के लिए **Hardware → Worker selection & multi-node setup** में एक या अधिक वर्कर चुनें और **Test datasets** दबाएँ। जाँच सहेजे गए परिवेश की कॉन्फ़िगरेशन का उपयोग करती है और दिखाए गए रैंक क्रम में होस्ट जाँचती है। डेटासेट में किए गए बदलाव पहले सहेजें। **Datasets → Test connection** ऑर्केस्ट्रेटर से कनेक्शन जाँचता है।

आप `simpletuner workers test-datasets ENV WORKER_ID [WORKER_ID ...]` भी चला सकते हैं। स्क्रिप्ट के लिए `--format json` जोड़ें। कोई होस्ट असफल या अनुपलब्ध होने पर एग्ज़िट कोड शून्य से अलग होगा। मैनेज किया गया डेटासेट स्नैपशॉट उपलब्ध होने पर वर्कर उसका उपयोग करता है। अन्यथा वह वर्कर की अपनी डेटासेट कॉन्फ़िगरेशन पढ़ता है। जाँच में डेटा स्रोत तक पहुँच और लोकल कैश की अनुमतियाँ शामिल हैं। नए कैश के लिए सबसे नज़दीकी मौजूदा पैरेंट डायरेक्टरी की जाँच होती है। केवल पढ़ने वाली जाँच में रिमोट कैश पर लिखने की अनुमति की पुष्टि संभव नहीं भी हो सकती है। यह जाँच ट्रेनिंग शुरू नहीं करती और लोकल कैश डायरेक्टरी नहीं बनाती।

जाँच में ट्रेनर के डेटासेट प्लेसहोल्डर और डिफ़ॉल्ट कैश डायरेक्टरी का उपयोग होता है। वितरित रन में हर वर्कर अपनी सभी स्थानीय GPU रैंक के पथ जाँचता है। वितरित रन की टोपोलॉजी उपलब्ध न होने पर भी सामान्य पथ जाँचे जाते हैं। जिन पथों को वितरित रैंक चाहिए, वे अनुपलब्ध दिखते हैं।

सभी चुने गए वर्कर खाली होने पर **Test group** से चयनित GPU पर एक छोटा NCCL all-reduce चलाएँ। परिणाम हर होस्ट की रैंक के अनुसार दिखता है। यह जाँच दिखाए गए पते और पोर्ट का उपयोग करती है और मॉडल लोड नहीं करती।

**Run** में होस्ट को मशीन रैंक के क्रम में चुनें। पहले चुने गए होस्ट की रैंक 0 होगी। सभी चुने गए होस्ट खाली होने पर जॉब शुरू होती है। हर होस्ट पर उतने ही GPU इस्तेमाल होते हैं जितने समूह के सबसे कम GPU वाले होस्ट पर हैं। Training Progress में जॉब के सभी वर्कर रैंक के क्रम में दिखते हैं।

डिफ़ॉल्ट रूप से सभी वर्कर पर एक ही GPU मॉडल होना चाहिए। H100 और H200 जैसे अलग-अलग CUDA मॉडल एक साथ इस्तेमाल करने के लिए **Allow mixed GPU models** चुनें। इस परिवेश के लिए सेटिंग को **Hardware** में सहेजें या केवल एक रन के लिए **Run** में चुनें। प्रति GPU बैच साइज़ सबसे कम मेमोरी वाले डिवाइस के अनुसार चुनें और **Test group** से NCCL कनेक्टिविटी जाँचें।

हर होस्ट पर अद्यतन वर्कर एजेंट चलाएँ। होस्ट आपस में संचार कर सकें और रैंक 0 का होस्टनाम हल कर सकें। एजेंट शुरू करने से पहले `SIMPLETUNER_WORKER_ADDRESS` में पहुँच योग्य होस्टनाम या IP दे सकते हैं। रैंक 0 पर `main_process_port` (डिफ़ॉल्ट 29500) और वितरित बैकएंड के लिए आवश्यक नेटवर्क ट्रैफ़िक की अनुमति दें। डेटासेट के पथ सभी होस्ट पर उपलब्ध होने चाहिए। DDP में नोड-लोकल आउटपुट होने पर रैंक 0 पूरा चेकपॉइंट इकट्ठा करता है। उसी टोपोलॉजी पर दोबारा शुरू करने से पहले इसे हर नोड के `output_dir` में कॉपी करें। FSDP और DeepSpeed के शार्डेड चेकपॉइंट के लिए साझा स्टोरेज चाहिए। [DDP / FSDP / DeepSpeed](../../DISTRIBUTED.hi.md)

**GPU Workers** में उस होस्ट के लिए **Configure Worker** खोलें जिसे आप रैंक 0 के रूप में इस्तेमाल करना चाहते हैं। ऐसा होस्टनाम या IP पता दर्ज करें जिस तक दूसरे वर्कर पहुँच सकें। ऑर्केस्ट्रेटर इस पते को सहेजता है और अगली समूह जाँचों तथा मल्टी-नोड रन में इस्तेमाल करता है। एजेंट द्वारा बताए गए पते का फिर से इस्तेमाल करने के लिए फ़ील्ड खाली करके सहेजें।

**Training GPU IDs** में डिवाइस उसी क्रम में चुनें जिस क्रम में वर्कर को उनका उपयोग करना है। ID उस एजेंट को दिखाई देने वाले CUDA डिवाइस के हैं। वर्कर की डिफ़ॉल्ट सेटिंग वापस पाने के लिए सभी चयन हटाएँ। समूह हर होस्ट पर समान संख्या में प्रोसेस चलाता है। सबसे कम उपलब्ध GPU वाले होस्ट की संख्या तक हर होस्ट के आवंटित GPU क्रम से लिए जाते हैं। **Hardware** में रिमोट वर्कर चुनने के बाद उनके GPU आवंटन **GPU Workers** में बदलें।

**Configure Worker** में **GPU circuit breaker** से उस वर्कर की अगली लॉन्च के लिए सॉफ़्टवेयर सर्किट ब्रेकर नियंत्रित करें। डिफ़ॉल्ट रूप से यह चालू रहता है और हार्डवेयर स्लोडाउन की पहली रीडिंग पर ट्रिप होता है। **Consecutive hardware slowdown polls** बढ़ाने पर उसी GPU से पाँच-सेकंड के अंतराल पर लगातार `hw_slowdown` रीडिंग चाहिए। ब्रेकर चालू होने पर पावर ब्रेक, ECC त्रुटि सीमा और शटडाउन के करीब का तापमान पहली रीडिंग पर भी इसे ट्रिप कर सकते हैं। अपडेट किया हुआ वर्कर एजेंट इस्तेमाल करें।

**Remove worker** बटन जाँचता है कि कौन-से सहेजे गए एनवायरनमेंट और सक्रिय ट्रेनिंग जॉब इस वर्कर का उपयोग कर रहे हैं। अगर वर्कर को कोई काम नहीं सौंपा गया है और वह किसी एनवायरनमेंट में नहीं चुना गया है, तो पुष्टि का बॉक्स चुनें। अगर डायलॉग में कोई एनवायरनमेंट या जॉब दिखता है, तो उसकी समीक्षा करें और बड़े अक्षरों में **DELETE** टाइप करें। वर्कर को हटाने से ट्रेनिंग रुक सकती है। सूची में दिखाए गए एनवायरनमेंट फिर से शुरू करने से पहले उनका वर्कर चयन अपडेट करें।

**Checkpoints** टैब सक्रिय ट्रेनिंग एनवायरनमेंट के अनुसार अपने आप बदलता है। रिमोट रन के लिए कार्ड लीड वर्कर की आउटपुट डायरेक्टरी के चेकपॉइंट दिखाते हैं। मल्टी-नोड जॉब में यह रैंक 0 होता है। टैब सक्रिय रन का उपयोग करता है, या उसके न होने पर उस एनवायरनमेंट में सबसे हाल में शुरू हुए रन का। लीड एजेंट का कनेक्ट होना ज़रूरी है। पूरे हुए रिमोट रन भी तब तक देखे जा सकते हैं, जब तक वर्कर के पास जॉब कॉन्फ़िगरेशन और आउटपुट डायरेक्टरी मौजूद हों।

ईज़ी मोड और पूरे फ़ॉर्म के रिज़्यूम चयनकर्ता **Checkpoints** टैब वाले स्रोत से चेकपॉइंट लेते हैं। ट्रेनिंग शुरू करने से पहले ऐसा वर्कर या साझा आउटपुट फ़ोल्डर चुनें जिसकी पहुँच चेकपॉइंट तक हो। चेकपॉइंट चुनने से उसकी फ़ाइलें कॉपी नहीं होतीं। किसी खास रन को देखने के लिए `GET /api/checkpoints` में `environment` और उस रन का `job_id` दें। लोकल और वर्कर जॉब के लिए चेकपॉइंट सूची रिकॉर्ड की गई आउटपुट डायरेक्टरी की होती है, जिसे दूसरे रन भी इस्तेमाल कर सकते हैं।

ऑर्केस्ट्रेटर लीड वर्कर के डेटासेट कॉन्फ़िगरेशन से क्रेडेंशियल फ़ील्ड और URL प्रमाणीकरण हटाकर उसका स्नैपशॉट सहेजता है। **Job Queue** में खत्म हुआ वर्कर जॉब चुनें और **Dataset configuration** खोलें। वर्कर ऑफ़लाइन होने पर भी उसका स्नैपशॉट देखा जा सकता है। जिन पुराने जॉब में स्नैपशॉट नहीं है, उनमें लॉन्च के समय भेजा गया डेटासेट कॉन्फ़िगरेशन उपलब्ध होने पर दिखता है। रन समाप्त होने या लोकल कॉपी सक्षम करने पर डेटासेट एडिटर लोकल कॉन्फ़िगरेशन इस्तेमाल करता है।

वर्कर मेट्रिक हिस्ट्री हर जॉब के सबसे हाल के असाइनमेंट के 720 तक सैंपल रखती है। हाल के सैंपल रखे जाते हैं और पुराने सैंपल की संख्या घटाई जाती है। ऑर्केस्ट्रेटर पहला सैंपल सहेजता है, ट्रेनिंग के दौरान हर 30 सेकंड में अधिकतम एक बार बदलाव सहेजता है, और वर्कर से पूर्णता, विफलता या रद्द होने की सूचना मिलने पर बचे हुए सैंपल सहेजता है। सर्वर अचानक बंद होने पर हाल के असहेजे सैंपल खो सकते हैं। मेट्रिक्स टैब हिस्ट्री वाले 100 तक रिमोट रन दिखाता है। जॉब रिकॉर्ड हटने तक उस जॉब की हिस्ट्री उपलब्ध रहती है।


## वितरित जॉब के दूसरे नोड की निगरानी

जॉब असाइन होने के बाद हर अतिरिक्त नोड के लिए एक पीयर टोकन बनाएं। ऑर्केस्ट्रेटर की जॉब कतार में दिखने वाली जॉब आईडी का उपयोग करें। उस नोड पर प्राप्त कनेक्शन कमांड चलाएं। हर पीयर Workers में दिखाई देता है और अपने GPU मेट्रिक्स भेजता है। मूल वर्कर जॉब को नियंत्रित करता है और प्रशिक्षण की प्रगति बताता है। पीयर को हटाने से उस नोड की निगरानी बंद हो जाती है।

```bash
curl -s -X POST http://localhost:8001/api/admin/workers \
  -H "Content-Type: application/json" \
  -d '{"name":"node-2","worker_type":"peer","job_id":"<job-id>"}'
```

## Labels

Labels flexible worker selection देते हैं:

**Worker creation पर labels असाइन करें:**

```bash
curl -s -X POST http://localhost:8001/api/admin/workers \
  -H "Content-Type: application/json" \
  -d '{
    "name": "worker-1",
    "labels": {
      "location": "us-west",
      "gpu_type": "a100",
      "team": "nlp"
    }
  }'
```

**Label के आधार पर workers चुनें:**

```bash
# team=nlp वाले workers match करें
curl -s -X POST http://localhost:8001/api/queue/submit \
  -d '{"config_name": "my-config", "worker_labels": {"team": "nlp"}}'

# gpu_type "a100" से शुरू होने वाले workers match करें
curl -s -X POST http://localhost:8001/api/queue/submit \
  -d '{"config_name": "my-config", "worker_labels": {"gpu_type": "a100*"}}'
```

## Admin Operations

### Workers सूचीबद्ध करें

```bash
curl -s http://localhost:8001/api/admin/workers | jq
```

Response:

```json
{
  "workers": [
    {
      "worker_id": "w_abc123",
      "name": "gpu-worker-1",
      "status": "idle",
      "worker_type": "persistent",
      "gpu_info": {"count": 2, "name": "A100"},
      "labels": {"location": "datacenter-a"},
      "provider": null,
      "current_job_id": null,
      "created_at": "2024-01-15T10:00:00Z",
      "connected_at": "2024-01-15T10:01:00Z",
      "connected": true,
      "last_heartbeat": "2024-01-15T10:30:00Z"
    }
  ],
  "total": 1
}
```

### Worker Drain करें

इस worker के लिए drain का अनुरोध करें।

```bash
curl -s -X POST http://localhost:8001/api/admin/workers/w_abc123/drain
```

ड्रेन करने पर मौजूदा जॉब पूरी हो सकती है और वर्कर को नई एकल या समूह जॉब नहीं मिलती। हार्टबीट, दोबारा कनेक्ट होने और ऑर्केस्ट्रेटर के पुनः आरंभ होने के बाद भी यह रोक बनी रहती है। GPU Workers में **Resume scheduling** चुनें या नीचे दिए कमांड चलाएँ। फिर कनेक्टेड और खाली होस्ट को नई जॉब मिल सकती है।

```bash
simpletuner workers drain WORKER_ID
simpletuner workers resume WORKER_ID
```

सूची से वर्कर आईडी चुनें। कमांड में उनका क्रम मशीन रैंक तय करता है। यह चयन केवल इस रन पर लागू होता है और परिवेश में सहेजा गया समूह बना रहता है।

```bash
simpletuner workers list
simpletuner workers configure WORKER_A --address gpu-a.internal --gpu-ids 0 1
simpletuner workers test-group WORKER_A WORKER_B
simpletuner jobs submit ENV --worker WORKER_A --worker WORKER_B --dry-run
simpletuner jobs submit ENV --worker WORKER_A --worker WORKER_B
```

### Worker का सोर्स कोड अपडेट करें { #update-a-workers-source }

**GPU Workers** में अगर वर्कर और ऑर्केस्ट्रेटर के चेकआउट साफ़ हैं और उनके Git ट्री एक जैसे हैं, तो मर्ज के बाद कमिट ID अलग होने पर भी **Up to date** दिखता है। **Needs update** का अर्थ है कि वर्कर की सामग्री पुराने कमिट की वजह से अलग है, वर्कर पुरानी रिलीज़ पर है या उसका कनेक्शन चेकपॉइंट गैलरी का समर्थन नहीं करता। तुलना का विवरण देखने के लिए संकेतक पर कर्सर रखें। **Different build** किसी नए या अलग शाखा वाले चेकआउट को भी दर्शा सकता है। ऑफ़लाइन वर्कर के लिए पिछली रिपोर्ट दिखाई देती है। अपडेट की ज़रूरत हो तो पहले चल रहे जॉब को पूरा होने दें, फिर इंस्टॉलेशन अपडेट करके वर्कर को रीस्टार्ट करें। दोबारा कनेक्ट होने पर संकेतक अपडेट हो जाता है।

अपने नियंत्रण वाले persistent worker के लिए `SIMPLETUNER_WORKER_UPDATE_CHECKOUT` को उसके समर्पित Git checkout पर सेट करें, जिसमें कोई स्थानीय बदलाव न हो। उसी checkout से worker के Python environment में `python -m pip install -e .` चलाएँ और worker को persistent मोड में शुरू करें। यह सुविधा तभी चालू करें जब आप orchestrator के worker प्रशासकों को `origin` से कोड चुनने की अनुमति देना चाहते हों।

`admin.workers` अनुमति वाला प्रशासक ये कमांड चला सकता है:

```bash
simpletuner workers update WORKER_ID --branch BRANCH --expected-revision FULL_SHA
simpletuner workers revision WORKER_ID
```

अपडेट का अनुरोध idle worker को नए काम लेने से रोकता है, पुष्टि करता है कि `origin` की निर्दिष्ट branch का नवीनतम commit अपेक्षित SHA ही है, और उस commit पर नई स्थानीय branch बनाता है या मौजूदा स्थानीय branch को केवल fast-forward करता है। फिर यह उसी Python कमांड से worker प्रक्रिया को बदल देता है। यह dependencies इंस्टॉल नहीं करता। स्थानीय बदलाव वाले checkout, केवल स्थानीय commits वाली या किसी दूसरे worktree में सक्रिय branch, और पहले से काम सौंपे गए worker स्वीकार नहीं किए जाते। सफलता या विफलता के बाद भी worker नए काम नहीं लेता।

`simpletuner workers resume WORKER_ID` से शेड्यूलिंग फिर शुरू करने से पहले पुष्टि करें कि `revision` अपेक्षित SHA है, `connected` true है, और `session_id` अपडेट कमांड से मिले मान से अलग है। केवल Git checkout बदलने का अर्थ यह नहीं है कि नई प्रक्रिया चल रही है।

### Token Rotate करें

Worker का authentication token फिर से जनरेट करें:

```bash
curl -s -X POST http://localhost:8001/api/admin/workers/w_abc123/token
```

पुराना token तुरंत invalid हो जाता है। नए token के साथ worker अपडेट करें।

### Worker हटाएँ

```bash
curl -s -X DELETE http://localhost:8001/api/admin/workers/w_abc123
```

ट्रेनिंग जॉब वाले वर्कर को हटाने से पहले जॉब पूरा होने दें, जब तक कि फ़ोर्स डिलीट न किया जाए। मॉनिटरिंग पीयर को जॉब के दौरान भी हटा सकते हैं।

## Security

### Token Authentication

- Workers `X-Worker-Token` header के जरिए authenticate करते हैं
- Tokens स्टोरेज से पहले SHA-256 hashed होते हैं
- बनाने और रोटेट करने पर जवाब में एजेंट के रजिस्ट्रेशन के लिए सादा टोकन मिलता है।
- सुरक्षा के लिए tokens समय-समय पर rotate करें

### Network Security

Production के लिए:

1. `--ssl` flag उपयोग करें या reverse proxy पर TLS terminate करें
2. Worker registration को trusted networks तक सीमित करें
3. `/api/workers/*` endpoints तक पहुँच सीमित करने के लिए firewall rules उपयोग करें

### Audit Logging

सभी worker actions लॉग होते हैं:

- Registration attempts (success/failure)
- Job dispatch events
- Status transitions
- Token rotations
- Admin operations

Log access के लिए [Audit Guide](AUDIT.md) देखें।

## Troubleshooting

### Worker कनेक्ट नहीं हो रहा

**"Connection refused"**
- Orchestrator URL और port सत्यापित करें
- Firewall rules inbound connections की अनुमति दे रहे हैं या नहीं जांचें
- सुनिश्चित करें कि orchestrator `--host 0.0.0.0` के साथ चल रहा है

**"Invalid token"**
- Token rotate हो गया होगा—नया token मांगें
- Token string में whitespace जांचें

**"SSL certificate verify failed"**
- वर्कर पर `SSL_CERT_FILE` को ऐसा CA बंडल दें जो ऑर्केस्ट्रेटर के प्रमाणपत्र को सत्यापित कर सके।

### Worker अप्रत्याशित रूप से offline हो जाता है

**हार्टबीट नहीं मिल रही है**
- worker और orchestrator के बीच network stability जांचें
- worker पर resource exhaustion (CPU/memory) देखें

**Process crash**
- worker logs में Python exceptions देखें
- GPU drivers काम कर रहे हैं या नहीं जांचें (`nvidia-smi`)
- training के लिए पर्याप्त disk space सुनिश्चित करें

### Jobs workers को dispatch नहीं हो रहे

**No idle workers**
- admin panel में worker status जांचें
- workers connected हैं और IDLE हैं या नहीं देखें
- job और workers के बीच label mismatch जांचें

**GPU requirements पूरी नहीं**
- job को जितने GPUs चाहिए, कोई worker उतने नहीं रखता
- training config में `--num_processes` समायोजित करें

## API Reference

### Worker Endpoints (Worker → Orchestrator)

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/workers/register` | POST | Register करें और capabilities रिपोर्ट करें |
| `/api/workers/stream` | GET | Job dispatch के लिए SSE stream |
| `/api/workers/heartbeat` | POST | Periodic keepalive |
| `/api/workers/queue?worker_id={id}` | GET | जाँचें कि कतार में मौजूद jobs के लिए अस्थायी worker को ऑनलाइन रहना चाहिए या नहीं |
| `/api/workers/job/{id}/status` | POST | Job progress रिपोर्ट करें |
| `/api/workers/job/{id}/validation` | POST | वैलिडेशन आउटपुट भेजें |
| `/api/workers/job/{id}/datasets` | POST | जॉब का डेटासेट कॉन्फ़िग भेजें |
| `/api/workers/job/{id}/dataset-copy` | GET | सक्रिय जॉब के लिए स्वीकृत डेटासेट फ़ाइलें डाउनलोड करें |

### Admin Endpoints (`admin.workers` permission आवश्यक)

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/admin/workers` | GET | सभी workers सूचीबद्ध करें |
| `/api/admin/workers` | POST | worker token बनाएं |
| `/api/admin/workers/{id}` | PATCH | `gpu_ids` या `distributed_address_override` सेट करें |
| `/api/admin/workers/{id}` | DELETE | worker हटाएँ |
| `/api/admin/workers/{id}/drain` | POST | worker drain करें |
| `/api/admin/workers/{id}/resume` | POST | वर्कर को फिर से जॉब देना शुरू करें |
| `/api/admin/workers/{id}/token` | POST | token rotate करें |

## See Also

- [Enterprise Guide](ENTERPRISE.md) - SSO, quotas, approval workflows
- [Job Queue](../../JOB_QUEUE.md) - Queue scheduling और priorities
- [Cloud Training](../cloud/README.md) - Cloud provider integration
- [API Tutorial](../../api/TUTORIAL.md) - REST API के जरिए local training
