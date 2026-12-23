# Cloud Training ट्यूटोरियल

यह गाइड SimpleTuner training jobs को cloud GPU infrastructure पर चलाने की प्रक्रिया बताती है। इसमें Web UI और REST API दोनों workflows शामिल हैं।

## प्रीरिक्विज़िट्स

- SimpleTuner इंस्टॉल और server चल रहा हो (देखें [local API tutorial](../../api/TUTORIAL.md#start-the-server))
- Local datasets captions के साथ तैयार हों (local training जैसे ही [dataset requirements](../../api/TUTORIAL.md#optional-upload-datasets-over-the-api-local-backends))
- कोई cloud provider account (देखें [Supported Providers](#provider-setup))
- API उपयोग के लिए: `curl` और `jq` वाला shell

## Provider Setup {#provider-setup}

Cloud training के लिए आपके चुने हुए provider की credentials चाहिए। अपने provider के setup guide को फॉलो करें:

| Provider | Setup Guide |
|----------|-------------|
| Replicate | [REPLICATE.md](REPLICATE.md#quick-start) |

Provider setup पूरा करने के बाद यहाँ लौटकर jobs submit करें।

## Quick Start

Provider कॉन्फ़िगर होने के बाद:

1. `http://localhost:8001` खोलें और **Cloud** tab पर जाएँ
2. API कुंजी जाँचने के लिए **Replicate → Account** खोलें।
3. **Model**, **Training** और **Dataset** में जॉब कॉन्फ़िगर करें।
4. **Run → Replicate** चुनें। सेव किए गए हार्डवेयर प्रोफ़ाइल की पुष्टि करें या इस रन के लिए दूसरा प्रोफ़ाइल चुनें, फिर **Continue** दबाएँ।
5. अनुमानित लागत, अपलोड होने वाले डेटासेट और मॉडल की डिलीवरी सेटिंग जाँचें। विज़ार्ड के अंतिम चरण में **Submit Job** या Quick मोड में **Submit** चुनें।

**Upload limit (Replicate):** Packaged archive 100 MiB या उससे कम होना चाहिए। इससे बड़े uploads submission से पहले block हो जाते हैं।

## प्रशिक्षित मॉडल प्राप्त करना

Training पूरी होने के बाद, मॉडल को किसी destination की जरूरत होती है। अपनी पहली job से पहले इनमें से एक कॉन्फ़िगर करें।

### Option 1: HuggingFace Hub (Recommended)

सीधे अपने HuggingFace अकाउंट पर push करें:

1. write access वाला [HuggingFace token](https://huggingface.co/settings/tokens) लें
2. environment variable सेट करें:
   ```bash
   export HF_TOKEN="hf_your_token_here"
   ```
3. **Publishing** tab में "Push to Hub" सक्षम करें और अपना repo name सेट करें

### Option 2: Webhook के जरिए Local Download

मॉडल्स को वापस अपनी मशीन पर upload करवाएँ। इसके लिए server को internet पर expose करना होगा।

ऑर्केस्ट्रेटर की टनल कनेक्ट करने या मौजूदा टनल इस्तेमाल करने के लिए **Cloud → Replicate → Job updates** में **Cloudflare Tunnel** खोलें। सार्वजनिक URL सहेजने के लिए **Use tunnel for Replicate** दबाएँ। किसी मौजूदा सर्वर का HTTPS मूल पता भी **Public URL** में डाल सकते हैं। हाथ से दर्ज किया गया पता लागू करने के लिए **Save URL** चुनें।

Models `~/.simpletuner/cloud_outputs/` में आएँगे

### Option 3: External S3

किसी भी S3-compatible endpoint (AWS S3, MinIO, Backblaze B2, Cloudflare R2) पर upload करें:

1. **Publishing** tab में S3 settings कॉन्फ़िगर करें
2. endpoint, bucket, access key, secret key दें

## Web UI Workflow

### Jobs सबमिट करना

1. **Model**, **Training** और **Dataset** में जॉब कॉन्फ़िगर करें।
2. **Run → Replicate** चुनें। सेव किए गए हार्डवेयर प्रोफ़ाइल की पुष्टि करें या इस रन के लिए दूसरा प्रोफ़ाइल चुनें, फिर **Continue** दबाएँ।
3. समीक्षा के दौरान रन को पहचानने के लिए उसका नाम भी दे सकते हैं।
4. अनुमानित लागत, अपलोड होने वाले डेटासेट और मॉडल की डिलीवरी सेटिंग जाँचें। विज़ार्ड के अंतिम चरण में **Submit Job** या Quick मोड में **Submit** चुनें।

**Don’t ask again** आगे के रन में सेव किया गया डिफ़ॉल्ट इस्तेमाल करता है और जॉब की समीक्षा फिर भी खुलती है। पुष्टि वापस चालू करने के लिए **Cloud → Replicate → Training defaults** में **Confirm hardware on Run** चालू करें।

Vast.ai पर चलाने के लिए [Vast.ai GPU वर्कर रजिस्टर करें](README.md)। फिर **Run → GPU workers** में उसे चुनें और **Review worker launch** दबाएँ।

### Jobs मॉनिटर करना

क्लाउड और स्थानीय जॉब की निगरानी के लिए **Job Queue** खोलें।

- **Status indicator**: Queued → Running → Completed/Failed
- **Live progress**: Training step, loss values (यदि उपलब्ध)
- **Cost tracking**: GPU time के आधार पर अनुमानित लागत

किसी job पर क्लिक करके विवरण देखें:
- Job configuration snapshot
- Real-time logs ( **View Logs** क्लिक करें)
- Actions: Cancel, Delete (completion के बाद)

### Replicate डैशबोर्ड

**Training defaults** में GPU का मॉडल और संख्या चुनें। प्रति घंटे की कीमत में चुने गए सभी GPU शामिल हैं। ब्राउज़र अगले रन के लिए आपका चयन सहेजता है।

सक्रिय कॉन्फ़िगरेशन और ट्रेनिंग डेटासेट जाँचें। आउटपुट का गंतव्य देखने के लिए **Model delivery** खोलें या सार्वजनिक वेबहुक URL सेट करने के लिए **Job updates** खोलें।

फ़ुटर में चुनी हुई अवधि का खर्च दिखता है। **Manage limit** से अलग साझा बजट तय होता है। **Account** में क्रेडेंशियल और गाइड हैं। **Billing** से Replicate नए टैब में खुलता है।

## API Workflow

### Job सबमिट करें

```bash
curl -s -X POST 'http://localhost:8001/api/cloud/jobs/submit?provider=PROVIDER' \
  -H 'Content-Type: application/json' \
  -d '{
    "config_name_to_load": "my-training-config",
    "tracker_run_name": "api-test-run"
  }' | jq
```

`PROVIDER` को अपने provider नाम (जैसे `replicate`) से बदलें।

या inline config के साथ submit करें:

```bash
curl -s -X POST 'http://localhost:8001/api/cloud/jobs/submit?provider=PROVIDER' \
  -H 'Content-Type: application/json' \
  -d '{
    "config": {
      "--model_family": "flux",
      "--model_type": "lora",
      "--pretrained_model_name_or_path": "black-forest-labs/FLUX.1-dev",
      "--output_dir": "/outputs/flux-lora",
      "--max_train_steps": 1000,
      "--lora_rank": 16
    },
    "dataloader_config": [
      {
        "id": "training-images",
        "type": "local",
        "dataset_type": "image",
        "instance_data_dir": "/data/datasets/my-dataset",
        "caption_strategy": "textfile",
        "resolution": 1024
      }
    ]
  }' | jq
```

### Job Status मॉनिटर करें

```bash
# Get job details
curl -s http://localhost:8001/api/cloud/jobs/JOB_ID | jq

# List all jobs
curl -s 'http://localhost:8001/api/cloud/jobs?limit=10' | jq

# Sync status of active jobs from provider
curl -s 'http://localhost:8001/api/cloud/jobs?sync_active=true' | jq
```

### Job Logs प्राप्त करें

```bash
curl -s http://localhost:8001/api/cloud/jobs/JOB_ID/logs | jq '.logs'
```

### Running Job Cancel करें

```bash
curl -s -X POST http://localhost:8001/api/cloud/jobs/JOB_ID/cancel | jq
```

### Completed Job Delete करें

```bash
curl -s -X DELETE http://localhost:8001/api/cloud/jobs/JOB_ID | jq
```

## CI/CD Integration

### Idempotent Job Submission

Idempotency keys के साथ duplicate jobs रोकें:

```bash
curl -s -X POST 'http://localhost:8001/api/cloud/jobs/submit?provider=PROVIDER' \
  -H 'Content-Type: application/json' \
  -d '{
    "config_name_to_load": "my-config",
    "idempotency_key": "ci-build-12345"
  }' | jq
```

यदि वही key 24 घंटे के भीतर दोबारा submit की जाती है, तो duplicate बनाने के बजाय मौजूदा job वापस मिलता है।

### GitHub Actions उदाहरण

```yaml
name: Cloud Training

on:
  push:
    branches: [main]
    paths:
      - 'training-configs/**'

jobs:
  train:
    runs-on: ubuntu-latest
    env:
      SIMPLETUNER_URL: ${{ secrets.SIMPLETUNER_URL }}
      SIMPLETUNER_API_KEY: ${{ secrets.SIMPLETUNER_API_KEY }}
    steps:
      - uses: actions/checkout@v4

      - name: Submit Training Job
        run: |
          RESPONSE=$(curl -fsS -H "X-API-Key: $SIMPLETUNER_API_KEY" -X POST "$SIMPLETUNER_URL/api/cloud/jobs/submit?provider=replicate" \
            -H 'Content-Type: application/json' \
            -d '{
              "config_name_to_load": "production-lora",
              "idempotency_key": "gh-${{ github.run_id }}",
              "tracker_run_name": "gh-run-${{ github.run_number }}"
            }')

          if [ "$(jq -r '.status' <<< "$RESPONSE")" = "pending_approval" ]; then
            echo "pending_approval"
            exit 1
          fi
          JOB_ID=$(jq -er 'select(.success) | .job_id' <<< "$RESPONSE")
          echo "Submitted job: $JOB_ID"
          echo "JOB_ID=$JOB_ID" >> $GITHUB_ENV

      - name: Wait for Completion
        run: |
          while true; do
            STATUS=$(curl -fsS -H "X-API-Key: $SIMPLETUNER_API_KEY" "$SIMPLETUNER_URL/api/cloud/jobs/$JOB_ID" | jq -er '.job.status')
            echo "Job status: $STATUS"

            case $STATUS in
              completed) exit 0 ;;
              failed|cancelled) exit 1 ;;
              *) sleep 60 ;;
            esac
          done
```

### API Key Authentication

Automated pipelines के लिए session auth की बजाय API keys बनाएं।

कुंजी बनाने के लिए खाता मेनू में **API Keys** खोलें। नीचे के API उदाहरण के लिए पहले साइन इन करें और सत्र की कुकी को `cookies.txt` में सहेजें। [API ट्यूटोरियल](../../api/TUTORIAL.hi.md).

**API के जरिए:**

```bash
curl -s -X POST 'http://localhost:8001/api/auth/api-keys' \
  -H 'Content-Type: application/json' \
  -b cookies.txt \
  -d '{
    "name": "ci-pipeline",
    "expires_days": 90,
    "scoped_permissions": ["job.submit", "job.view.own"]
  }'
```

पूर्ण key केवल एक बार लौटता है। इसे सुरक्षित रखें।

**API key का उपयोग:**

```bash
curl -s -X POST 'http://localhost:8001/api/cloud/jobs/submit?provider=PROVIDER' \
  -H 'Content-Type: application/json' \
  -H "X-API-Key: $SIMPLETUNER_API_KEY" \
  -d '{...}'
```

**Scoped permissions:**

| Permission | Description |
|------------|-------------|
| `job.submit` | नए jobs submit करें |
| `job.view.own` | अपने jobs देखें |
| `job.cancel.own` | अपने jobs cancel करें |
| `job.view.all` | सभी jobs देखें (admin) |

## Troubleshooting

Provider-specific समस्याओं (credentials, queuing, hardware) के लिए provider डॉक्यूमेंटेशन देखें:

- [Replicate Troubleshooting](REPLICATE.md#troubleshooting)

### General Issues

**Data Upload Fails**
- dataset paths मौजूद हैं और readable हैं या नहीं जांचें
- zip packaging के लिए उपलब्ध disk space जांचें
- browser console या API response में errors देखें

**Webhook Not Receiving Events**
- आपका local instance publicly accessible है (tunnel चल रहा है) या नहीं देखें
- webhook URL सही है या नहीं जांचें (https:// सहित)
- SimpleTuner terminal output में webhook handling errors देखें

## API Reference

### Provider-Agnostic Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/cloud/jobs` | GET | Optional filters के साथ jobs सूचीबद्ध करें |
| `/api/cloud/jobs/submit` | POST | नया training job submit करें |
| `/api/cloud/jobs/sync` | POST | Provider से jobs sync करें |
| `/api/cloud/jobs/{id}` | GET | Job details प्राप्त करें |
| `/api/cloud/jobs/{id}/logs` | GET | Job logs लाएँ |
| `/api/cloud/jobs/{id}/cancel` | POST | Running job cancel करें |
| `/api/cloud/jobs/{id}` | DELETE | Completed job delete करें |
| `/api/cloud/metrics` | GET | Job और cost metrics प्राप्त करें |
| `/api/cloud/cost-limit/status?provider=replicate` / `/api/cloud/cost-limit/status?provider=vast` | GET | वर्तमान cost limit status प्राप्त करें |
| `/api/cloud/providers/{provider}/config` | PUT | Provider settings अपडेट करें |
| `/api/cloud/storage/{bucket}/{key}` | PUT | S3-compatible upload endpoint |

Provider-specific endpoints के लिए देखें:
- [Replicate API Reference](REPLICATE.md#api-reference)

Full schema विवरण के लिए OpenAPI docs `http://localhost:8001/docs` देखें।

## See Also

- [README.md](README.md) – आर्किटेक्चर ओवरव्यू और provider status
- [REPLICATE.md](REPLICATE.md) – Replicate provider setup और विवरण
- [ENTERPRISE.md](../server/ENTERPRISE.md) – SSO, approvals, और governance
- [End-to-end cloud operations tutorial](OPERATIONS_TUTORIAL.md) – Production deployment और monitoring
- [End-to-end local API Tutorial](../../api/TUTORIAL.md) – API के जरिए complete local training
- [Dataloader Configuration](../../DATALOADER.md) – डेटासेट सेटअप संदर्भ
