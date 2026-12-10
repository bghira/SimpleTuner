# AnyFlow

SimpleTuner NVIDIA AnyFlow को flow-matching models के लिए दो स्पष्ट training stages के रूप में implement करता है। दोनों
stages ऐसे model को train करते हैं जो current flow time `t` और interval endpoint `r` प्राप्त करता है।

- `stage=forward` NVIDIA का forward MeanFlow objective implement करता है।
- `stage=onpolicy` forward objective को co-train करते हुए Flow Map Backward Simulation और on-policy DMD implement करता है।

हटाए गए `online_teacher` और `linear` target modes SimpleTuner-specific objectives थे और अब accept नहीं किए जाते।

NVIDIA के released checkpoints के साथ Wan continuation example के लिए
[AnyFlow Continuation Quickstart](../quickstart/ANYFLOW.hi.md) देखें।


Qwen Image 2.1 में FlowMap interval conditioning उपलब्ध है। [तीन-stage Qwen पायलट](../quickstart/QWEN_IMAGE_2-1.hi.md) में CC12M के लंबे captions, e621 और थोड़े Domokun examples मिलाए जाते हैं, फिर regularisation के साथ छोटा refinement होता है। Base-prediction anchor preservation जाँचता है; यह Qwen में guidance distillation होने का प्रमाण नहीं है।

Compiled AnyFlow training में teacher, generator, discriminator और अलग gradient modes, padding तथा batch sizes के लिए हर Dynamo frame पर अस्थायी रूप से कम-से-कम 32 variants की अनुमति होती है। उपयोगकर्ता की बड़ी सीमा बनी रहती है और run के बाद पुरानी सीमा वापस आती है। Torch 2.11 में default आठ variants खत्म होने पर checkpoint recomputation eager execution में जा सकती है और saved-tensor metadata check विफल हो सकता है। बदलती caption lengths के लिए `dynamo_dynamic: true` इस्तेमाल करें; Qwen पायलट में यह चालू है।

AnyFlow checkpoint में हर प्रक्रिया के लिए `anyflow_rng_state_<rank>.pt` शामिल होता है। यह interval sampling और on-policy rollout में इस्तेमाल होने वाले निजी random generator की स्थिति सुरक्षित रखता है। Resume करते समय stage, seed, dataset settings और distributed topology समान होनी चाहिए। इस स्थिति के बिना पुराने checkpoint से सटीक continuation संभव नहीं है, इसलिए उन्हें अस्वीकार किया जाता है; उनके adapter से नया run शुरू करने के लिए `init_lora` और नया optimizer इस्तेमाल करें।

`init_lora` डिफ़ॉल्ट रूप से adapter में सहेजा गया step पढ़ता है। नया stage शुरू करते समय `init_lora_step: 0` सेट करें, ताकि step budget और scheduler शून्य से शुरू हों।

Adapter export में tensor names से regional compiler wrappers हटते हैं और interval-embedding tensors सुरक्षित रहते हैं। सामान्य और compiled, दोनों models इन्हें दोबारा लोड कर सकते हैं। `diffusion_ratio: 1.0` पर सभी intervals में `r=t` होता है, इसलिए target preparation शून्य योगदान वाली दो finite-difference predictions छोड़ देता है।

## Forward Stage

```json
{
  "model_type": "lora",
  "distillation_method": "anyflow",
  "distillation_config": {
    "anyflow": {
      "stage": "forward",
      "diffusion_ratio": 0.5,
      "consistency_ratio": 0.25,
      "central_difference_epsilon": 0.005,
      "meanflow_weight_type": "beta08",
      "meanflow_adaptive_weighting": true,
      "gate_value": 0.25,
      "deltatime_type": "r",
      "loss_weight": 1.0
    }
  }
}
```

हर global batch के लिए forward stage:

1. दो uniform flow times sample करता है और उन्हें `t >= r` में sort करता है।
2. 50% samples को diffusion intervals (`r=t`), 25% को endpoint intervals (`r=0`), और बाकी को arbitrary intervals देता है।
3. दोनों endpoints पर model scheduler का flow shift apply करता है।
4. straight latent flow path पर central difference evaluate करता है।
5. MeanFlow tangent target बनाता है और NVIDIA का normalized `beta08` timestep weighting apply करता है।
6. हर non-diffusion sample को global diffusion-branch loss mean के विरुद्ध balance करता है।

## On-Policy Stage

इस stage को forward-stage AnyFlow adapter से `init_lora` और नई optimizer state के साथ शुरू करें। Training-state checkpoint केवल उसी stage, dataset configuration और distributed topology के भीतर resume करें:

```json
{
  "model_type": "lora",
  "lora_type": "standard",
  "init_lora": "path-or-repo-to-forward-anyflow-adapter",
  "init_lora_step": 0,
  "learning_rate": 0.000002,
  "optimizer_beta1": 0.0,
  "optimizer_beta2": 0.999,
  "optimizer_config": "weight_decay=0.0",
  "distillation_method": "anyflow",
  "distillation_config": {
    "anyflow": {
      "stage": "onpolicy",
      "cotrain_forward": true,
      "rollout_step_counts": [2, 4, 8, 16, 50],
      "dmd_weight": 1.0,
      "dmd_batch_size": 1,
      "real_score_guidance_scale": 0.0,
      "discriminator_lr": 0.000002,
      "discriminator_betas": [0.0, 0.999],
      "discriminator_weight_decay": 0.0,
      "discriminator_grad_clip": 1.0
    }
  }
}
```

on-policy stage तीन score roles इस्तेमाल करता है। Standard LoRA training इनके बीच एक frozen base transformer share करती है:

- loaded AnyFlow adapter generator है।
- adapters disabled वाला base model frozen real score है।
- अलग से optimized `anyflow_discriminator` adapter fake score है।

हर generator update `rollout_step_counts` से rollout budget चुनता है, differentiable FlowMap rollout चलाता है, shifted uniform
time पर generated latent में noise जोड़ता है, और NVIDIA का normalized DMD gradient apply करता है। हर discriminator update
no-grad student rollout चलाता है, logit-normal shifted time sample करता है, और normal flow target पर fake score train करता
है। discriminator adapter और optimizer हर SimpleTuner checkpoint के साथ `anyflow_discriminator.safetensors` और
`anyflow_discriminator_optim.pt` के रूप में save होते हैं।

MiniMax-H3 में पहले से CFG distillation है, इसलिए इसके on-policy runs में आम तौर पर `real_score_guidance_scale=0` रखा जाना चाहिए।
जिन models को external real-score CFG pass चाहिए, उन्हें negative text embeddings cache करने होंगे और scale explicitly set किया जा सकता है।

जब `--seed` set होता है, AnyFlow MeanFlow intervals, rollout schedules, rollout latents, DMD noise, और DMD sigmas को
per-device isolated Torch generator से sample करता है। इससे unrelated training code के global Torch RNG consume करने पर
भी AnyFlow samples stable रहते हैं। यह CUDA attention backward को bit-stable नहीं बनाता।

## Shared Configuration

- `stage`: `forward` या `onpolicy`। Default: `forward`।
- `diffusion_ratio`: `r=t` use करने वाला global batch fraction। Default: `0.5`।
- `consistency_ratio`: `r=0` use करने वाला global batch fraction। Default: `0.25`।
- `central_difference_epsilon`: normalized shifted-time offset। Default: `0.005`, NVIDIA के `5/1000` से matching।
- `meanflow_weight_type`: `beta08` या `uniform`। Default: `beta08`।
- `meanflow_adaptive_weighting`: non-diffusion samples को diffusion branch के विरुद्ध balance करता है। Default: `true`।
- `gate_value`: FlowMap delta-timestep embedding blend। Default: `0.25`।
- `deltatime_type`: `r` या `t-r`। Default: `r`।
- `loss_weight`: forward MeanFlow loss multiplier। Default: `1.0`।

## Limits

- AnyFlow को model-specific FlowMap interval conditioning वाला flow-matching model चाहिए।
- on-policy training अभी standard PEFT LoRA मांगता है। Base share करने से हर DDP rank पर generator, real-score, और discriminator के बड़े transformer copies allocate नहीं होते।
- Joint MiniMax-H3 audio-video training reject की जाती है। Video schedule shift 12 use करता है और audio shift 3; AV training valid होने से पहले native dual-schedule MeanFlow targets और rollouts implement करने होंगे।
- Text encoder training SimpleTuner के सभी distillation methods में disabled है।
- Validation `AnyFlowValidationScheduler` use करता है, जो registered FlowMap model components को अगला interval endpoint देता है।

## Logs

Forward training `anyflow_forward_loss`, timestep और interval values, और global branch fractions जोड़ती है। On-policy
training `anyflow_dmd_loss`, `anyflow_dmd_gradient_norm`, `anyflow_dmd_sigma`, और `anyflow_rollout_steps` भी जोड़ती है।

## AnyFlow 2 · ट्रैजेक्टरी डिस्टिलेशन

AnyFlow 2 उन फ़्लो-मैचिंग मॉडलों पर मानक PEFT LoRA प्रशिक्षित करता है जो AnyFlow v1 के समय अंतराल का समर्थन करते हैं। द्विदिश Wan टेक्स्ट-टू-वीडियो और Anima केवल कैप्शन वाले डेटासेट भी स्वीकार करते हैं।

अपने मॉडल और वेरिएंट के लिए काम करने वाली छवि, वीडियो या ऑडियो कॉन्फ़िगरेशन से शुरू करें। `distillation_method=anyflow2` सेट करें और v1 के `stage` तथा `deltatime_type` विकल्प हटाएँ। संदर्भ छवियों, एडिट मास्क, कीफ़्रेम और वाणी या संगीत की कंडीशनिंग के साथ मूल डेटालोडर बनाए रखें। इन मॉडलों के लिए `data_free_latent_shape` छोड़ दें।

हर बैच से लेटेंट का आकार और कंडीशनिंग मिलती है। दोनों ऑप्टिमाइज़र एक ही कंडीशनिंग के साथ स्वतंत्र ट्रैजेक्टरी सैंपल करते हैं। प्रशिक्षण में हर अंतराल के लिए एक फ़ॉरवर्ड पास होता है। गाइडेंस 1 पर वैलिडेशन में हर ऑयलर चरण के लिए एक फ़ॉरवर्ड पास होता है। हर बैच में एक ही लक्ष्य मोडैलिटी रखें।

### Wan T2V / Anima

हर बैच जनरेटर और उत्पन्न वितरण का अनुमान लगाने वाले अडैप्टर के लिए अलग प्रॉम्प्ट देता है। बैच आकार प्रति ऑप्टिमाइज़र तय करें और कैप्शन डेटासेट को टेक्स्ट एम्बेडिंग कैश से जोड़ें। चेकपॉइंट से आगे बढ़ते समय डेटासेट, टोपोलॉजी, ग्रेडिएंट संचय और रोलआउट सेटिंग बनाए रखें।

```json
{
  "distillation_method": "anyflow2",
  "distillation_config": {
    "anyflow2": {
      "num_horizon_basis": 128, "shift": 10.0, "final_step_size_scale": 0.3,
      "rollout_step_choices": [4], "data_free_latent_shape": [16, 21, 60, 104],
      "regression_mirror_raw": true, "guidance_scale": 5.0, "teacher_guidance_skip_layers": [12],
      "trajectory_loss_weight": 1.0, "distribution_loss_weight": 1.0, "dm_warmup_iters": 200
    }
  }
}
```

प्रशिक्षण एक डिवाइस, डेटा-पैरेलल प्रतिकृतियों और ऐसे FSDP2 सेटअप पर चलता है जिनमें हर रैंक को पैच का पूरा क्रम मिलता है। स्थानीय मॉडल के लिए `model_card_base_model` में सार्वजनिक Hub आईडी देने पर वह एक्सपोर्ट किए गए अडैप्टर के मेटाडेटा में दर्ज होती है।
