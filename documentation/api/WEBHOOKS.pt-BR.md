# Referencia de eventos de webhook

_Este arquivo e gerado automaticamente por `scripts/generate-webhook-documentation.py`. Nao edite manualmente._

## lifecycle.stage

| Chave do estágio | Status | Rótulo | Mensagem | Severidade | Origem |
| --- | --- | --- | --- | --- | --- |
| benchmark_base_model | running | Benchmarking base model | Base model benchmark begins | — | simpletuner/helpers/training/trainer.py:4800 |
| benchmark_base_model | completed | Benchmarking base model | Base model benchmark completed | — | simpletuner/helpers/training/trainer.py:4820 |
| checkpoint_save | running | Saving Checkpoint | Saving checkpoint to {save_path} | — | simpletuner/helpers/training/trainer.py:6709 |
| checkpoint_save | completed | Saving Checkpoint | Saved checkpoint to {save_path} | — | simpletuner/helpers/training/trainer.py:6760 |
| checkpoint_save_distiller | running | Saving Distillation States | Saving distillation states to {save_path_tmp} | — | simpletuner/helpers/training/trainer.py:6668 |
| checkpoint_save_distiller | completed | Saving Distillation States | Saved distillation states to {save_path_tmp} | — | simpletuner/helpers/training/trainer.py:6677 |
| final_validation | running | Running Final Validations | Generating final validation images... | — | simpletuner/helpers/training/trainer.py:7885 |
| final_validation | completed | Running Final Validations | Final validation images completed | — | simpletuner/helpers/training/trainer.py:7902 |
| init_data_backend | running | Configuring data backends | Configuring data backends... (this may take a while!) | — | simpletuner/helpers/training/trainer.py:2722 |
| init_data_backend | completed | Configuring data backends | Completed configuring data backends. | — | simpletuner/helpers/training/trainer.py:2745 |
| init_data_backend | failed | Configuring data backends | Failed to load data backends: {e} | — | simpletuner/helpers/training/trainer.py:2774 |
| init_load_base_model | running | Loading base model | webhook_msg | — | simpletuner/helpers/training/trainer.py:2692 |
| init_load_base_model | completed | Loading base model | Base model has loaded. | — | simpletuner/helpers/training/trainer.py:2704 |
| init_prepare_models | running | Preparing model components | Preparing model components | — | simpletuner/helpers/training/trainer.py:4506 |
| init_prepare_models | completed | Preparing model components | Completed preparing model components | — | simpletuner/helpers/training/trainer.py:4680 |
| init_resume_checkpoint | completed | Resume Checkpoint | No model to resume. Beginning fresh training run. | — | simpletuner/helpers/training/trainer.py:5129 |
| init_resume_checkpoint | running | Resume Checkpoint | Resuming model: {path} | — | simpletuner/helpers/training/trainer.py:5193 |
| init_resume_checkpoint | completed | Resume Checkpoint | Resumed from global_step {self.state['global_resume_step']} | — | simpletuner/helpers/training/trainer.py:5239 |
| init_resume_checkpoint | completed | Resuming checkpoint | — | info | simpletuner/helpers/training/trainer.py:5287 |
| init_vae_cache | completed | VAE Cache initialising | VAE cache initialization complete | — | simpletuner/helpers/caching/vae.py:2298 |
| model_save | running | Saving Final Model | Finalizing model and saving to {self.config.output_dir} | — | simpletuner/helpers/training/trainer.py:7873 |
| model_save | completed | Saving Final Model | Model saved to {self.config.output_dir} | — | simpletuner/helpers/training/trainer.py:7996 |
| training_abort | completed | Training Aborted | Aborting training run. | — | simpletuner/helpers/training/trainer.py:6091 |
| training_complete | completed | Training Complete | Training run complete. | — | simpletuner/helpers/training/trainer.py:8007 |
| type | — | readable_type | — | — | simpletuner/helpers/webhooks/mixin.py:23 |

## training.status

| Status | Mensagem | Severidade | Origem |
| --- | --- | --- | --- |
| failed | Training failed: {e} | error | simpletuner/helpers/training/trainer.py:2072 |
| running | — | — | simpletuner/helpers/training/trainer.py:5794 |
| running | initial_msg | info | simpletuner/helpers/training/trainer.py:6021 |
| running | — | — | simpletuner/helpers/training/trainer.py:7595 |
| running | — | — | simpletuner/helpers/training/trainer.py:7645 |

## notification

| Mensagem | Título | Severidade | Origem |
| --- | --- | --- | --- |
| Collected the following data backends: {collected_data_backend_keys} | — | info | simpletuner/helpers/training/trainer.py:2807 |
| Could not update learning rate scheduler LR value. | — | warning | simpletuner/helpers/training/trainer.py:5222 |
| Failed to pin EMA to CPU: {e} | — | warning | simpletuner/helpers/training/trainer.py:4459 |
| Prepared sample debug info | — | debug | simpletuner/helpers/image_manipulation/training_sample.py:465 |
| Training configuration initialized | Training Config | — | simpletuner/helpers/training/trainer.py:5456 |
| Training job has started, configuration has begun. | — | — | simpletuner/helpers/training/trainer.py:2215 |
| message | — | message_level | simpletuner/helpers/training/trainer.py:5859 |
| message | title or "Error" | error | simpletuner/helpers/webhooks/events.py:185 |

## error

| Mensagem | Título | Severidade | Origem |
| --- | --- | --- | --- |
| Could not initialize trackers: {e} | — | error | simpletuner/helpers/training/trainer.py:5450 |
| Failed to run training: {e} | Fatal Error | error | simpletuner/helpers/training/trainer.py:2064 |

## training.checkpoint

| Rótulo | Caminho | Final | Severidade | Origem |
| --- | --- | --- | --- | --- |
| Checkpoint saved to {save_path} | save_path | — | — | simpletuner/helpers/training/trainer.py:6768 |
