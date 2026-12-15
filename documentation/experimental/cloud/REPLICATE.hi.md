# Replicate Integration

Replicate ML models चलाने के लिए एक cloud प्लेटफ़ॉर्म है। SimpleTuner Replicate के Cog container सिस्टम का उपयोग करके cloud GPUs पर training jobs चलाता है।

- **Default model:** `simpletuner/advanced-trainer-h100`
- **Default GPU:** H100
- **Selectable profiles:** `h100`, `h100-x2`, `h100-x4`, `h100-x8`, `l40s`, `l40s-x2`, `l40s-x4`, `l40s-x8`

## Quick Start

1. [Replicate account](https://replicate.com/signin) बनाएं और [API token](https://replicate.com/account/api-tokens) प्राप्त करें
2. Environment variable सेट करें:
   ```bash
   export REPLICATE_API_TOKEN="r8_your_token_here"
   simpletuner server
   ```
3. **Cloud → Replicate** में प्लग आइकन पर क्लिक करके API कनेक्शन जाँचें। सेटअप पूरा करें और **Training defaults** में डिफ़ॉल्ट GPU मॉडल और संख्या चुनें।
4. **Run → Replicate** चुनें। सेव किए गए हार्डवेयर प्रोफ़ाइल की पुष्टि करें या इस रन के लिए दूसरा प्रोफ़ाइल चुनें, फिर **Continue** दबाएँ।
5. अनुमानित लागत, अपलोड होने वाले डेटासेट और मॉडल की डिलीवरी सेटिंग जाँचें। विज़ार्ड के अंतिम चरण में **Submit Job** या Quick मोड में **Submit** चुनें। SimpleTuner डेटा अपलोड करने से पहले चुनी गई ट्रेनिंग कॉन्फ़िगरेशन की जाँच करता है। दोबारा सबमिट करने से पहले त्रुटियाँ ठीक करें। सिर्फ़ चेतावनी होने पर आगे बढ़ सकते हैं।

निजी कुंजी इस्तेमाल करने के लिए उसे **Cloud → Replicate → Account → My API Credentials** में **Replicate** प्रदाता के साथ सहेजें। सिर्फ़ एक सक्रिय कुंजी हो तो उसका नाम चाहे जो हो, वह अपने आप चुनी जाती है। कई Replicate कुंजियाँ हों तो जिस कुंजी का इस्तेमाल करना है, उसका नाम `api_token` रखें। कोई निजी कुंजी न चुनी गई हो, तो SimpleTuner साझा सर्वर टोकन का इस्तेमाल कर सकता है।

## Data Flow

| Data Type | Destination | Retention |
|-----------|-------------|-----------|
| Training images | Replicate upload servers (GCP) | Job के बाद delete |
| Training config | Replicate API | Job metadata के साथ stored |
| API token | सर्वर का परिवेश या WebUI का **Save & Connect** फ़ॉर्म | फ़ॉर्म में दर्ज टोकन सर्वर की सीक्रेट फ़ाइल में सहेजा जाता है |
| Trained model | HuggingFace Hub, S3, या local | आपके नियंत्रण में |
| Job logs | Replicate servers | 30 days |

**Upload limit:** Replicate की file upload API 100 MiB तक के archive स्वीकार करती है। SimpleTuner जब packaged archive इस सीमा से बड़ा हो, तो submission को block करता है।

<details>
<summary>Data path details</summary>

1. **Upload:** Local images → HTTPS POST → `api.replicate.com`
2. **Training:** Replicate डेटा को ephemeral GPU instance पर डाउनलोड करता है
3. **Output:** Trained model → आपका configured destination
4. **Cleanup:** Job पूरा होने के बाद Replicate training data हटाता है

अधिक जानकारी के लिए [Replicate Security Docs](https://replicate.com/docs/reference/security) देखें।

</details>

## Hardware & Costs {#costs}

| Hardware | VRAM | Cost | Best For |
|----------|------|------|----------|
| H100 | 80GB | Replicate pricing देखें | बड़े मॉडल, full fine-tuning |
| L40S | 48GB | Replicate pricing देखें | छोटे LoRA training |

**Don’t ask again** आगे के रन में सेव किया गया डिफ़ॉल्ट इस्तेमाल करता है और जॉब की समीक्षा फिर भी खुलती है। पुष्टि वापस चालू करने के लिए **Cloud → Replicate → Training defaults** में **Confirm hardware on Run** चालू करें।

आप CLI से भी प्रोफ़ाइल चुन सकते हैं।

```bash
simpletuner cloud jobs submit my-config --hardware-profile h100-x4
```

### Typical Training Costs

| Training Type | Steps | Time | Cost |
|---------------|-------|------|------|
| LoRA (Flux) | 1000 | 30-60 min | $2-4 |
| LoRA (Flux) | 2000 | 1-2 hours | $4-8 |
| LoRA (SDXL) | 2000 | 45-90 min | $3-6 |
| Full fine-tune | 5000+ | 4-12 hours | $15-50 |

### Cost Protection

अनुमान चुने गए GPU की संख्या और दर पर आधारित है। प्रेडिक्शन पूरा होने पर प्रदाता से मिला समय उपलब्ध हो तो उसका उपयोग होता है। चेतावनी, रोक और वैकल्पिक रद्दीकरण के लिए [साझा खर्च सीमा](README.md#spending-limits) देखें।

## Results Delivery

### Option 1: HuggingFace Hub (Recommended)

1. `HF_TOKEN` environment variable सेट करें
2. Publishing tab → "Push to Hub" सक्षम करें
3. `hub_model_id` सेट करें (जैसे `username/my-lora`)
   सिर्फ़ नाम देने पर प्रकाशन टोकन वाले खाते का इस्तेमाल होता है। स्पष्ट `namespace/name` बदला नहीं जाता।

### Option 2: Webhook के जरिए Local Download

ऑर्केस्ट्रेटर की टनल कनेक्ट करने या मौजूदा टनल इस्तेमाल करने के लिए **Cloud → Replicate → Job updates** में **Cloudflare Tunnel** खोलें। सार्वजनिक URL सहेजने के लिए **Use tunnel for Replicate** दबाएँ। किसी मौजूदा सर्वर का HTTPS मूल पता भी **Public URL** में डाल सकते हैं। हाथ से दर्ज किया गया पता लागू करने के लिए **Save URL** चुनें।

Models `~/.simpletuner/cloud_outputs/` में डाउनलोड होंगे

### Option 3: External S3

Publishing tab में S3 publishing कॉन्फ़िगर करें (AWS S3, MinIO, Backblaze B2, आदि)।

## Network Configuration {#network}

### API Endpoints {#api-endpoints}

SimpleTuner इन Replicate endpoints से कनेक्ट करता है:

| Destination | Purpose | Required |
|-------------|---------|----------|
| `api.replicate.com` | API calls (job submission, status) | Yes |
| `*.replicate.delivery` | File uploads/downloads | Yes |
| `www.replicatestatus.com` | Status page API | No (degrades gracefully) |
| `api.replicate.com/v1/webhooks/default/secret` | Webhook signing secret | हस्ताक्षरित प्रेडिक्शन अपडेट के लिए |

### Webhook Source IPs {#webhook-ips}

ऑर्केस्ट्रेटर हर प्रेडिक्शन कॉलबैक के हस्ताक्षर की जाँच करता है। यदि आप स्रोत पतों को भी सीमित करते हैं, तो अनुमति सूची चालू करने से पहले अपने परिनियोजन के पते सत्यापित करें। [Replicate](https://replicate.com/docs/topics/webhooks/verify-webhook)

### Firewall Rules {#firewall}

**Outbound (SimpleTuner → Replicate):**

| Destination | Port | Purpose |
|-------------|------|---------|
| `api.replicate.com` | 443 | API calls |
| `*.replicate.delivery` | 443 | File uploads/downloads |
| `replicate.com` | 443 | Model metadata |

## Production Deployment

**Cloud → Replicate → Job updates** में **Cloudflare Tunnel** खोलकर ऑर्केस्ट्रेटर कनेक्ट करें या पहले से जुड़े टनल का उपयोग करें। सार्वजनिक URL सहेजने के लिए **Use tunnel for Replicate** चुनें। यदि होस्टनाम Cloudflare Access से सुरक्षित है, तो `/api/webhooks/replicate/prediction` और `/api/webhooks/replicate/probe` पर मशीन अनुरोधों को अनुमति दें। ऑर्केस्ट्रेटर अपडेट पर Replicate का हस्ताक्षर सत्यापित करता है। प्रोब केवल कनेक्टिविटी जाँचता है।

Webhook endpoint: **`POST /api/webhooks/replicate/prediction`**

Cloud tab में अपना public URL (path के बिना) सेट करें। SimpleTuner webhook path अपने आप जोड़ देता है।

मैन्युअल रिवर्स प्रॉक्सी में ऊपर दिए गए दोनों कॉलबैक पथ ऑर्केस्ट्रेटर तक पहुँचाएँ। WebUI और अन्य API मार्गों पर मौजूदा पहुँच नियंत्रण रखें। मॉडल स्थानीय रूप से प्राप्त करने के लिए `PUT /api/cloud/storage/{bucket}/{key}` भी फ़ॉरवर्ड करें ताकि ट्रेनिंग जॉब अपने टोकन से अपलोड कर सके।

<details>
<summary>nginx configuration</summary>

```nginx
upstream simpletuner {
    server 127.0.0.1:8080;
}

server {
    listen 443 ssl http2;
    server_name training.yourcompany.com;

    ssl_certificate     /etc/ssl/certs/training.crt;
    ssl_certificate_key /etc/ssl/private/training.key;

    location ~ ^/api/webhooks/replicate/(prediction|probe)$ {
        proxy_pass http://simpletuner;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }

    location / {
        allow 10.0.0.0/8;
        allow 172.16.0.0/12;
        allow 192.168.0.0/16;
        deny all;

        proxy_pass http://simpletuner;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

</details>

<details>
<summary>Caddy configuration</summary>

```caddyfile
training.yourcompany.com {
    @webhook path /api/webhooks/replicate/prediction /api/webhooks/replicate/probe
    handle @webhook {
        reverse_proxy localhost:8080
    }

    @internal remote_ip 10.0.0.0/8 172.16.0.0/12 192.168.0.0/16
    handle @internal {
        reverse_proxy localhost:8080
    }

    respond "Forbidden" 403
}
```

</details>

<details>
<summary>Traefik configuration (Docker)</summary>

```yaml
services:
  simpletuner:
    image: simpletuner:latest
    labels:
      - "traefik.enable=true"
      - "traefik.http.services.simpletuner.loadbalancer.server.port=8080"
      - "traefik.http.routers.webhook.rule=Host(`training.yourcompany.com`) && (Path(`/api/webhooks/replicate/prediction`) || Path(`/api/webhooks/replicate/probe`))"
      - "traefik.http.routers.webhook.tls=true"
```

</details>

## Webhook Events {#webhook-events}

प्रबंधित प्रेडिक्शन कॉलबैक के लिए SimpleTuner `start` और `completed` माँगता है। `completed` में अंतिम स्थिति `succeeded`, `failed` या `canceled` मिलती है। [Replicate](https://replicate.com/docs/topics/webhooks/setup-webhook)

## Troubleshooting {#troubleshooting}

**"REPLICATE_API_TOKEN not set"**
- variable export करें: `export REPLICATE_API_TOKEN="r8_..."`
- सेट करने के बाद SimpleTuner restart करें

**"Invalid token" या validation fails**
- Token `r8_` से शुरू होना चाहिए
- [Replicate dashboard](https://replicate.com/account/api-tokens) से नया token बनाएं
- extra spaces या newlines जांचें

**Job "queued" में अटका**
- GPUs busy होने पर Replicate jobs queue करता है
- [Replicate status page](https://replicate.statuspage.io/) देखें

**Training fails with OOM**
- batch size घटाएँ
- gradient checkpointing सक्षम करें
- full fine-tuning की जगह LoRA उपयोग करें

**Webhook events नहीं मिल रहे**
- सुनिश्चित करें कि tunnel चल रहा है और accessible है
- webhook URL में `https://` शामिल हो
- मैन्युअल टेस्ट: `curl -X POST https://your-url/api/webhooks/replicate/probe -d '{}'`

**Proxy के जरिए कनेक्शन issues**
```bash
# Replicate तक proxy connectivity टेस्ट करें
curl -x http://proxy:8080 https://api.replicate.com/v1/account

# Environment जांचें
env | grep -i proxy
```

## API Reference {#api-reference}

| Endpoint | Description |
|----------|-------------|
| `GET /api/cloud/providers/replicate/versions` | Model versions सूचीबद्ध करें |
| `GET /api/cloud/providers/replicate/validate` | Credentials validate करें |
| `GET /api/cloud/providers/replicate/billing` | Credit balance प्राप्त करें |
| `PUT /api/cloud/providers/replicate/token` | API token save करें |
| `DELETE /api/cloud/providers/replicate/token` | API token हटाएँ |
| `POST /api/cloud/jobs/submit` | Training job submit करें |
| `POST /api/webhooks/replicate/prediction` | Webhook receiver |

## Links

- [Replicate Documentation](https://replicate.com/docs)
- [SimpleTuner on Replicate](https://replicate.com/simpletuner/advanced-trainer-h100)
- [Replicate API Tokens](https://replicate.com/account/api-tokens)
- [Replicate Status Page](https://replicate.statuspage.io/)
