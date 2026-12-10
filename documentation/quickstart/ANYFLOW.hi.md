# AnyFlow continuation quickstart

यह guide downstream Wan dataset पर AnyFlow training objective जारी रखने के लिए है। implementation overview के लिए [AnyFlow](../experimental/ANYFLOW.hi.md) देखें।

NVIDIA AnyFlow के public checkpoints full Diffusers pipelines हैं जिनमें full transformer weights हैं, LoRA adapters नहीं। उन repositories को `init_lora` में न दें। `init_lora` सिर्फ तब इस्तेमाल करें जब आपके पास SimpleTuner-compatible LoRA file या repository हो।

## कौन सा checkpoint इस्तेमाल करें

pretrained transformer के लिए bidirectional T2V AnyFlow checkpoints इस्तेमाल करें:

- `nvidia/AnyFlow-Wan2.1-T2V-1.3B-Diffusers`
- `nvidia/AnyFlow-Wan2.1-T2V-14B-Diffusers`

text encoder, tokenizer, VAE, और scheduler के लिए original Wan checkpoint रखें:

- `Wan-AI/Wan2.1-T2V-1.3B-Diffusers`
- `Wan-AI/Wan2.1-T2V-14B-Diffusers`

FAR checkpoints (`nvidia/AnyFlow-FAR-*`) causal AnyFlow transformer architecture इस्तेमाल करते हैं और इस SimpleTuner quickstart का target नहीं हैं।

## Example config

normal Wan quickstart config से शुरू करें और model तथा distillation fields बदलें:

```json
{
  "model_family": "wan",
  "model_type": "lora",
  "pretrained_model_name_or_path": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
  "pretrained_t5_model_name_or_path": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
  "pretrained_vae_model_name_or_path": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
  "pretrained_transformer_model_name_or_path": "nvidia/AnyFlow-Wan2.1-T2V-1.3B-Diffusers",
  "pretrained_transformer_subfolder": "transformer",
  "data_backend_config": "config/wan/multidatabackend.json",
  "output_dir": "output/wan-anyflow-lora",
  "lora_rank": 32,
  "lora_alpha": 32,
  "train_batch_size": 1,
  "gradient_accumulation_steps": 1,
  "learning_rate": 0.0001,
  "max_train_steps": 1000,
  "distillation_method": "anyflow",
  "distillation_config": {
    "anyflow": {
      "stage": "forward",
      "diffusion_ratio": 0.5,
      "consistency_ratio": 0.25,
      "central_difference_epsilon": 0.005,
      "gate_value": 0.25,
      "deltatime_type": "r",
      "loss_weight": 1.0
    }
  }
}
```

SimpleTuner directory से training चलाएं:

```bash
simpletuner train
```

resulting LoRA distilled AnyFlow transformer से continue करता है और downstream fine-tuning के दौरान AnyFlow objective active रखता है।

## अगर आपके पास AnyFlow LoRA है

अगर extracted AnyFlow LoRA अलग से published है, तो original Wan base checkpoint इस्तेमाल करें और adapter को `init_lora` से load करें:

```json
{
  "model_family": "wan",
  "model_type": "lora",
  "pretrained_model_name_or_path": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
  "pretrained_t5_model_name_or_path": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
  "pretrained_vae_model_name_or_path": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
  "init_lora": "your-org/anyflow-wan21-1.3b-lora",
  "lora_rank": 32,
  "lora_alpha": 32,
  "distillation_method": "anyflow"
}
```

LoRA rank और target modules published adapter से match होने चाहिए। full transformer checkpoint `init_lora` के लिए valid नहीं है।

## LoRA extraction के बारे में

full AnyFlow transformer से LoRA extract करना theoretically possible है, लेकिन यह conversion project है। SimpleTuner में experimental scripts हैं:

```bash
python scripts/extract_peft_lora.py \
  Wan-AI/Wan2.1-T2V-1.3B-Diffusers \
  nvidia/AnyFlow-Wan2.1-T2V-1.3B-Diffusers \
  output/anyflow-wan21-1.3b-r32.safetensors \
  --rank 32
```

LyCORIS/LoCon के लिए same arguments और `--algo locon` के साथ `scripts/extract_lycoris_adapter.py` इस्तेमाल करें।

conversion matching Wan base transformer और AnyFlow transformer load करता है, matching linear weights के deltas निकालता है, deltas को low-rank LoRA matrices में factorize करता है, compatible adapter save करता है, और result validate करता है।

यह approximate और rank-dependent है। default target SimpleTuner के Wan PEFT defaults (`to_q,to_k,to_v,to_out.0`) से match करता है। `--target-modules all-linear` तभी इस्तेमाल करें जब downstream config भी वही modules target करे।

## मौजूदा limits

- public NVIDIA AnyFlow model license noncommercial है; derived adapters publish करने से पहले upstream model card देखें।
- AnyFlow validation registered FlowMap-capable pipelines के लिए distiller scheduler hook से wired है। custom या external validation paths को model component में `r_timestep` या `timestep_r` pass करना होगा।
- on-policy stage अभी standard PEFT LoRA मांगता है, ताकि उसका discriminator frozen base transformer share कर सके।

## AnyFlow 2 · ट्रैजेक्टरी डिस्टिलेशन

अपने मॉडल और वेरिएंट के लिए काम करने वाली छवि, वीडियो या ऑडियो कॉन्फ़िगरेशन से शुरू करें। `distillation_method=anyflow2` सेट करें और v1 के `stage` तथा `deltatime_type` विकल्प हटाएँ। संदर्भ छवियों, एडिट मास्क, कीफ़्रेम और वाणी या संगीत की कंडीशनिंग के साथ मूल डेटालोडर बनाए रखें। इन मॉडलों के लिए `data_free_latent_shape` छोड़ दें।

```json
{
  "distillation_method": "anyflow2",
  "validation_guidance": 1.0,
  "validation_num_inference_steps": 4,
  "distillation_config": {
    "anyflow2": {"rollout_step_choices": [4], "guidance_scale": 1.0}
  }
}
```

SimpleTuner वैलिडेशन इंटरवल हेड को अपने आप सक्रिय करता है। प्रशिक्षित हेड और शेड्यूलर वाले नेटिव पाइपलाइन को सीधे चलाते समय उसकी कॉल को `with pipe.scheduler.prediction_context():` के अंदर रखें।

### Wan T2V / Anima

Wan की संदर्भ सेटिंग में वैश्विक बैच 16, शिक्षक गाइडेंस 5 और इन्फ़रेंस के चार चरणों पर गाइडेंस 1 है। जारी किए गए EMA चेकपॉइंट को बदलें और परिणामी फ़ाइल को मूल 14B मॉडल के साथ `init_lora` में दें। Anima अपने मूल वज़न से शुरू करता है।

```bash
python scripts/convert_anyflow2_wan.py AnyFlow2-Wan2.1-T2V-14B-4step.pt wan-anyflow2.safetensors
```

अपने मॉडल परिवार का कैप्शन-आधारित उदाहरण चुनें। निर्यातित अडैप्टर में आधार फलनों की संख्या, समय शिफ़्ट और अंतिम चरण का स्केल दर्ज होता है।

- `wan/t2v-480p-14b-2.1/default/anyflow2.peft-lora`
- `anima/base-v1.0/default/anyflow2.peft-lora`

कॉपी की गई `dataloader.json` फ़ाइल का पथ `data_backend_config` में दें और उसमें `instance_data_dir` को अपने कैप्शन फ़ोल्डर पर सेट करें। साथ दिए गए चार JSONL प्रॉम्प्ट सेटअप की जाँच के लिए हैं। Wan का उदाहरण हर डेटा-पैरेलल रैंक पर हर भूमिका के लिए एक नमूना लेता है। संदर्भ का वैश्विक बैच आकार 16 पाने के लिए 16 रैंक चलाएँ या स्थानीय बैच आकार और ग्रेडिएंट संचय बदलें। दोनों ऑप्टिमाइज़र अलग-अलग बैच इस्तेमाल करते हैं।
