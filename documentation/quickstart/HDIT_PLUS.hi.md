# HDiT+ क्विकस्टार्ट

HDiT+ टेक्स्ट से पिक्सेल स्पेस में इमेज बनाने का ओपन-सोर्स शोध इम्प्लीमेंटेशन है। इसका आधार Katherine Crowson, Stefan Andreas Baumann, Alex Birch, Tanishq Mathew Abraham, Daniel Z. Kaplan और Enrico Shippole का **Hourglass Diffusion Transformer** है। मूल HDiT बारीक जानकारी के लिए नेबरहुड अटेंशन चलाता है, कम रेज़ोल्यूशन में ग्लोबल अटेंशन के लिए टोकन मिलाता है और डिकोडर तथा स्किप कनेक्शन से डिटेल वापस लाता है। मूल प्रयोगों में क्लास-कंडीशन्ड ImageNet और अनकंडीशन्ड FFHQ शामिल थे। [HDiT शोधपत्र](https://proceedings.mlr.press/v235/crowson24a.html) · [मूल कोड](https://github.com/crowsonkb/k-diffusion)

लक्ष्य शोध बजट में शुरू से टेक्स्ट-कंडीशन्ड मॉडल ट्रेन करने का खुला तरीका उपलब्ध कराना था। कम रेज़ोल्यूशन के प्रयोगों के बाद मुख्य रन 256 px से 512 px तक पहुँचा और चार होस्ट पर कुल 32 H200 का इस्तेमाल किया। एक अलग 8× L40S होस्ट पर इमेज एडिटिंग के प्रयोग हुए। आवरग्लास संरचना, रीजनल कंपाइलेशन और स्थानीय Webshart कैश लागत नियंत्रित रखने में मदद करते हैं। [टेक्स्ट-टू-इमेज चेकपॉइंट](https://huggingface.co/SimpleTuner/hdit-plus-512px) · [एडिट चेकपॉइंट](https://huggingface.co/SimpleTuner/hdit-plus-512px-edit)

## मॉडल और प्रशिक्षण

- **RGB फ़्लो मैचिंग।** डीनॉइज़र शोर वाले RGB पैच से साफ़ RGB का अनुमान लगाता है। प्रशिक्षण में फ़्लो मैचिंग लॉस के लिए इस अनुमान को वेलोसिटी में बदला जाता है। Skrample का Euler सैंपलर शिफ़्ट किए गए नॉइज़ शेड्यूल पर गाइडेंस के बाद मिले साफ़ RGB अनुमान का सीधे उपयोग करता है। बारीक स्तरों पर 4×4 पैच और नेबरहुड अटेंशन है। 2×2 मर्ज से बॉटलनेक के टोकन एक चौथाई हो जाते हैं। इमेज की ऊँचाई और चौड़ाई 8 से विभाज्य रखें।
- **दो फ़्रीज़ किए हुए टेक्स्ट एन्कोडर।** SigLIP 2 So400m Long और UMT5 Base क्रमशः 256 और 512 टोकन देते हैं। नए लेआउट दोनों की अंतिम से पिछली परत के फ़ीचर अलग प्रोजेक्ट करते हैं, मास्क वाले टोकन जोड़ते हैं और हर ब्लॉक में क्रॉस-अटेंशन करते हैं। JSON कैप्शन में SigLIP को `high_level_description` और UMT5 को 512 टोकन की सीमा में समाने वाला JSON ऑब्जेक्ट मिलता है। प्रशिक्षण एक स्ट्रीम हटा सकता है। `256px` में CFG के लिए पूरा कैप्शन भी ड्रॉप होता है। [SigLIP Long](https://huggingface.co/fancyfeast/so400m-long) · [UMT5 Base](https://huggingface.co/google/umt5-base)
- **बॉटलनेक लूप।** `hdit_coarse_loops: 2` उन्हीं वेट को दो बार चलाता है। प्रशिक्षण में साझा डिकोडर हर पास को सुपरवाइज़ करता है। सैंपलिंग में आखिरी पास डिकोड होता है। पैरामीटर संख्या समान रहती है और कंप्यूट बढ़ता है। [Looped Diffusion Transformer](https://arxiv.org/abs/2609.40305)
- **H100 SXM पर टेक्स्ट अटेंशन।** प्रति GPU 32 इमेज और 768 टेक्स्ट स्लॉट वाले समर्थित BF16 बैच में `kohaku-fa-auto` दिखने वाले टोकन को एक साथ रखता है और पूरी तरह मास्क की गई टाइलों को छोड़ देता है। दो लूप और 16 बॉटलनेक ब्लॉक वाला टीचर मॉडल बिना ग्रेडिएंट वाले एक ही फ़ॉरवर्ड पास में टेक्स्ट के K और V टेंसर का दोबारा इस्तेमाल कर सकता है। इसके लिए 2.25 GiB अतिरिक्त GPU मेमोरी लगती है। स्टूडेंट मॉडल हर लूप में इन प्रोजेक्शन की फिर से गणना करता है।
- **iREPA।** चुने गए बॉटलनेक ब्लॉक के प्रोजेक्ट किए फ़ीचर को फ़्रीज़ किए गए DINOv2 के साफ़ RGB फ़ीचर से स्थानिक रूप से अलाइन किया जाता है। [iREPA शोधपत्र](https://arxiv.org/abs/2512.10794) · [गाइड](../experimental/IREPA.md)
- **Explorative Modeling (XM)।** एडिट प्रयोगों में हर इमेज के लिए एक ही टाइमस्टेप पर दो नॉइज़ उम्मीदवार इस्तेमाल हुए। प्रशिक्षण सबसे कम लॉस वाला उम्मीदवार चुनता है और लूप लॉस में भी वही चयन रखता है। सैंपलिंग Euler से होती है। [XM शोधपत्र](https://arxiv.org/abs/2607.27372) · [गाइड](../experimental/EXPLORATION_MODELING.md)
- **ऑप्टिमाइज़ेशन और एडिटिंग।** µP इनिशियलाइज़ेशन, कम्पेन्सेटेड BF16 AdamW, EMA और रीजनल कंपाइलेशन इस्तेमाल होते हैं। एडिट लेआउट में अलाइन की गई RGB रेफ़रेंस के लिए शून्य से शुरू होने वाला प्रोजेक्शन है। `128px-edit-dca` हाल की परतों के अपडेट को इमेज अटेंशन में मिलाता है। [DeepCrossAttention](https://arxiv.org/abs/2502.06785)

## पूरे डीनॉइज़र को विशेषज्ञ के रूप में इस्तेमाल करना

512px का MoE चेकपॉइंट हर चित्र के लिए दस पूर्ण HDiT+ डीनॉइज़रों में से एक चुनता है। राउटर `expert_sigma_boundaries` में दिए गए नौ शोर स्तरों से शुरू होता है और मास्क लगाए गए SigLIP तथा UMT5 एम्बेडिंग के आधार पर वर्तमान या पड़ोसी अंतराल का विशेषज्ञ चुनता है। प्रशिक्षण में 5% उदाहरणों के लिए एक पड़ोसी विशेषज्ञ भी उसी शोरयुक्त चित्र को संसाधित करता है। दोनों की पुनर्निर्माण त्रुटियों से राउटर सीखता है। CFG के दोनों मूल्यांकन सकारात्मक प्रॉम्प्ट से चुने गए विशेषज्ञ का उपयोग करते हैं।

इस चेकपॉइंट में `near_clean_probability` का मान 0.1 है। डिफ़ॉल्ट फ़्लो सैम्पलर 10% नमूने पहली सीमा (σ = 0.25) से नीचे के अंतराल से समान प्रायिकता के साथ चुनता है। नीचे दिए उदाहरण से मूल या EMA भार लोड करें।

```python
import torch
from simpletuner.helpers.models.hdit_plus.transformer import HDiTPlusTransformer2DModel

repo = "SimpleTuner/hdit-plus-512px-moe-10e"
denoiser = HDiTPlusTransformer2DModel.from_pretrained(repo, subfolder="transformer_ema", torch_dtype=torch.bfloat16)
```

**Apple silicon पर इन्फ़रेंस।** `denoiser.eval().to("mps")` चलाएँ, इनपुट टेंसर भी `"mps"` पर ले जाएँ और `torch.inference_mode()` या `torch.no_grad()` के अंदर डीनॉइज़र को कॉल करें। HDiT+ लोकल अटेंशन के लिए Metal का उपयोग करता है और समर्थित आकार वाले FP32 टेंसर पर कुछ और ऑपरेशन भी एक साथ करता है। प्रशिक्षण के लिए अब भी CUDA और KohakuFA-CuTe ज़रूरी हैं।

## पूरा मॉडल ट्रेन करें

HDiT+ वाला SimpleTuner चेकआउट, KohakuFA-CuTe नेबरहुड अटेंशन समर्थित CUDA एनवायरनमेंट और हर वर्कर पर Webshart 0.9.10 या बाद का संस्करण इस्तेमाल करें। उदाहरण डीनॉइज़र को शुरू से इनिशियलाइज़ करता है और फ़्रीज़ किए टेक्स्ट एन्कोडर व DINOv2 डाउनलोड करता है। यह `256px` आर्किटेक्चर को 512 px के लक्ष्य पिक्सेल एरिया पर ट्रेन करता है। हार्डवेयर के अनुसार `train_batch_size` और प्रोसेस की संख्या तय करें। [इंस्टॉलेशन](../INSTALL.md) · [वितरित प्रशिक्षण](../DISTRIBUTED.hi.md#webshart-cache-and-startup)

```bash
python -m pip install "webshart[hub]>=0.9.10"
simpletuner train example=hdit_plus/256px/default/public-webshart-full
```

पहले `config.json` और `multidatabackend.json` बदलने के लिए `simpletuner examples copy hdit_plus/256px/default/public-webshart-full --dest config` चलाएँ। प्रबंधित प्रशिक्षण के लिए वर्कर रजिस्टर करें और ऑर्केस्ट्रेटर में यह उदाहरण चुनें। [प्रशिक्षण API](../api/TUTORIAL.md)

उदाहरण क्रमिक शार्ड-लोकल सैंपलिंग और ऑनलाइन टेक्स्ट एन्कोडिंग इस्तेमाल करता है। स्टेप बजट से संगत डेटासेट विंडो के अनुसार मेटाडेटा तैयार करते हैं। दो लूप, iREPA और EMA चालू हैं। हर 1,000 स्टेप पर वैलिडेशन और हर 10,000 पर चेकपॉइंट होता है। XM के लिए `xm_enabled: true`, `xm_training_target: "noise"` और `xm_candidate_count: 2` सेट करें और अतिरिक्त कंप्यूट के अनुसार बैच साइज़ बदलें। हर होस्ट का शार्ड कैश बजट कुल 576 GiB है। स्थानीय SSD या NVMe पर शार्ड साइज़ के आधार पर बजट बदलें। केवल LAION Aesthetics पर वर्गाकार सेंटर क्रॉप है।

`dataloader_prefetch` चालू होने पर HDiT+ एक CPU थ्रेड पर बिना क्रॉप किए RGB पिक्सेल तैयार करता है। साथ ही एक्सेलरेटर कैप्शन को एनकोड करता है। यह उन इमेज डेटासेट पर लागू होता है जिनमें हर बैच के लिए टेक्स्ट एनकोड किया जाता है और कंडीशनिंग इमेज का उपयोग नहीं होता।

## पिक्सेल आर्ट चेकपॉइंट

ऐसा टेक्स्ट-टू-इमेज चेकपॉइंट चुनें जिसे ट्रेन करते समय ट्रांसफ़ॉर्मर कॉन्फ़िगरेशन में `pixel_size` का मान धनात्मक पूर्णांक था। 4 का अर्थ है कि हर सेल में 4×4 RGB पिक्सेल हैं। हर इमेज के मेटाडेटा में `pixel_size` दें। यह मान न होने पर लोडर साफ़ ग्रिड से आकार का अनुमान लगा सकता है। मूल स्केल पर क्रॉप करें या लक्ष्य आकार की इमेज इस्तेमाल करें। ऊँचाई और चौड़ाई दोनों 8 और सेल के आकार से विभाज्य होनी चाहिए। इस मोड में RGB रेफ़रेंस इस्तेमाल नहीं कर सकते।

ट्रेनिंग मूल प्रेडिक्शन को बनाए रखते हुए सेल के अंदर रंग के अंतर पर पेनल्टी लगाती है। डिफ़ॉल्ट मान बदलने के लिए वैलिडेशन प्रॉम्प्ट में `"pipeline_options": {"pixel_size": 4}` सेट करें। पाइपलाइन आखिरी सैंपलिंग स्टेप के बाद हर सेल का औसत लेती है। मूल परिणाम देखने के लिए `pipeline_options` में `"enforce_pixel_grid": false` जोड़ें।

## डेटासेट

उदाहरण की इमेज बाइट और उनसे मेल खाते Webshart इंडेक्स Hugging Face पर सार्वजनिक हैं। हर स्रोत की इस्तेमाल की शर्तें देखें।

| डेटासेट | इमेज स्रोत | Webshart इंडेक्स |
| --- | --- | --- |
| Midjourney V6 Recap | [Photoroom/midjourney-v6-recap](https://huggingface.co/datasets/Photoroom/midjourney-v6-recap) | [webshart/midjourney-v6-recap-metadata](https://huggingface.co/datasets/webshart/midjourney-v6-recap-metadata) |
| DALL·E 3 High Quality Captions | [ProGamerGov/synthetic-dataset-1m-dalle3-high-quality-captions](https://huggingface.co/datasets/ProGamerGov/synthetic-dataset-1m-dalle3-high-quality-captions) | [webshart/synthetic-dataset-1m-dalle3-high-quality-captions-metadata](https://huggingface.co/datasets/webshart/synthetic-dataset-1m-dalle3-high-quality-captions-metadata) |
| CC12M structured captions | [laion/conceptual-captions-12m-webdataset](https://huggingface.co/datasets/laion/conceptual-captions-12m-webdataset) | [webshart/cc12m-structured-captions](https://huggingface.co/datasets/webshart/cc12m-structured-captions) |
| e621 2024 WebP | [NebulaeWis/e621-2024-webp-4Mpixel](https://huggingface.co/datasets/NebulaeWis/e621-2024-webp-4Mpixel) | [webshart/e621-2024-webp-4Mpixel-webshart-indices](https://huggingface.co/datasets/webshart/e621-2024-webp-4Mpixel-webshart-indices) |
| Terminus Photo Aesthetics | [webshart/terminusresearch-photo-aesthetics](https://huggingface.co/datasets/webshart/terminusresearch-photo-aesthetics) | इमेज और मेटाडेटा |
| Terminus Photo Anatomy | [webshart/terminusresearch-photo-anatomy](https://huggingface.co/datasets/webshart/terminusresearch-photo-anatomy) | इमेज और मेटाडेटा |
| LAION Aesthetics 512 | [limingcv/LAION_Aesthetics_512](https://huggingface.co/datasets/limingcv/LAION_Aesthetics_512) | [webshart/LAION_Aesthetics_512-metadata](https://huggingface.co/datasets/webshart/LAION_Aesthetics_512-metadata) |

H200 शोध रन में निजी S3 पर नए कैप्शन वाला [DataComp-1B](https://huggingface.co/datasets/UCSC-VLAA/Recap-DataComp-1B) इमेज कैप्चर भी इस्तेमाल हुआ। सार्वजनिक उदाहरण को डाउनलोड किए जा सकने वाले इमेज शार्ड चाहिए, इसलिए इसमें DataComp शामिल नहीं है। एडिट प्रयोगों में [ScaleEdit-12M](https://huggingface.co/datasets/InternVL-U/ScaleEdit-12M) और उसका [Webshart मेटाडेटा](https://huggingface.co/datasets/webshart/ScaleEdit-12M-metadata), [MultiGen depth](https://huggingface.co/datasets/limingcv/MultiGen-20M_depth), [DW Pose](https://huggingface.co/datasets/dimitribarbot/dw_pose_controlnet) और [OpenPose](https://huggingface.co/datasets/raulc0399/open_pose_controlnet) और स्थानीय रूप से बदला गया [Danbooru OpenPose](https://huggingface.co/datasets/heziiiii/danbooru_openpose) इस्तेमाल हुए। इनके लिए एडिट लेआउट और अलाइन किए इनपुट व टारगेट के जोड़े चाहिए।
