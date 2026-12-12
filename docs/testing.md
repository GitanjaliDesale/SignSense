# Testing report

Environment where these results were produced: Linux sandbox, Python 3.13, scikit-learn 1.9, MediaPipe 0.10.32,
**without** Streamlit, streamlit-webrtc, Plotly or TensorFlow installed, and **without** the MediaPipe
`hand_landmarker.task` model or any ISL dataset (the sandbox has no network route to PyPI, Kaggle or Google storage).
Re-run on your own machine with `python -m pytest -v` and update the "Actual" column.

**Automated result: 68 passed, 1 skipped, 0 failed** (`python -m pytest`).

## Coverage of the required test list

| # | Requirement | Test(s) | Result here |
|---|---|---|---|
| 1 | Valid dataset loading | `test_valid_dataset_is_counted...`, `test_extraction_handles_no_hand_images`, `test_features_roundtrip...` | Pass (stub detector, tiny generated images) |
| 2 | Missing dataset handling | `test_missing_dataset_raises_helpful_error`, `test_empty_dataset_folder_raises` | Pass |
| 3 | Invalid image format | `test_unsupported_extension_rejected` | Pass |
| 4 | Corrupt image handling | `test_corrupt_image_rejected`, `test_truncated_png_rejected`, `test_extraction_counts_unreadable_files` | Pass |
| 5 | Image preprocessing | `test_valid_png_decodes_to_rgb`, `test_large_image_is_downscaled_not_upscaled` | Pass |
| 6 | Landmark extraction with fixtures | `test_hand_detector.py` (mocked MediaPipe result, drawing) | Pass. **Real MediaPipe inference was NOT run** (model file unavailable) |
| 7 | Feature vector dimensions | `test_feature_vector_dimension` and invariance tests | Pass |
| 8 | Model loading | `test_model_save_and_load_roundtrip`, `test_missing_model_raises...`, `test_feature_dim_mismatch_detected` | Pass |
| 9 | Prediction output format | `test_prediction_output_format_and_confidence_range` | Pass |
| 10 | Confidence range | same | Pass |
| 11 | Missing hand detection | `test_missing_hand_gives_no_hand_status`, `test_service_reports_no_hand...` | Pass |
| 12-14 | Sentence forming, deleting, clearing | `test_sentence_builder.py` | Pass |
| 15 | Empty text-to-speech input | `test_speech_rejects_empty_text` | Pass (Python side only; browser speech not run) |
| 16 | Configuration | `test_config.py` | Pass |
| 17 | Evaluation results loading | `test_results_loading_missing_and_empty`, `test_full_training_pipeline...` | Pass |
| - | Keras ANN + NumPy export parity | `test_keras_ann_trains_and_numpy_export_matches` | **Skipped** (TensorFlow not installed here) |

The training integration test and the model-quality sanity test use **synthetic landmark data** generated in
`tests/conftest.py`. They prove the code path works. They say nothing about real-world accuracy, and no
synthetic number is ever written to `results/`.

## Every automated test

| ID | Test | Status |
|---|---|---|
| T01 | `test_config.py` :: `test_paths_are_relative_to_repo_and_exist_as_dirs` | PASSED |
| T02 | `test_config.py` :: `test_split_fractions_sum_to_one` | PASSED |
| T03 | `test_config.py` :: `test_app_name_and_models` | PASSED |
| T04 | `test_feature_extraction.py` :: `test_feature_vector_dimension` | PASSED |
| T05 | `test_feature_extraction.py` :: `test_no_hand_returns_none` | PASSED |
| T06 | `test_feature_extraction.py` :: `test_invalid_shapes_and_nan_are_ignored` | PASSED |
| T07 | `test_feature_extraction.py` :: `test_translation_and_scale_invariance` | PASSED |
| T08 | `test_feature_extraction.py` :: `test_single_hand_sets_presence_flags` | PASSED |
| T09 | `test_feature_extraction.py` :: `test_two_hands_order_independent_of_input_order` | PASSED |
| T10 | `test_feature_extraction.py` :: `test_more_than_two_hands_are_truncated` | PASSED |
| T11 | `test_hand_detector.py` :: `test_missing_model_file_raises_clear_error` | PASSED |
| T12 | `test_hand_detector.py` :: `test_convert_result_scales_coordinates` | PASSED |
| T13 | `test_hand_detector.py` :: `test_convert_result_no_hands` | PASSED |
| T14 | `test_hand_detector.py` :: `test_draw_hands_changes_pixels_and_keeps_shape` | PASSED |
| T15 | `test_image_validation.py` :: `test_valid_png_decodes_to_rgb` | PASSED |
| T16 | `test_image_validation.py` :: `test_unsupported_extension_rejected[hand.gif]` | PASSED |
| T17 | `test_image_validation.py` :: `test_unsupported_extension_rejected[hand.txt]` | PASSED |
| T18 | `test_image_validation.py` :: `test_unsupported_extension_rejected[hand]` | PASSED |
| T19 | `test_image_validation.py` :: `test_unsupported_extension_rejected[hand.pdf]` | PASSED |
| T20 | `test_image_validation.py` :: `test_empty_file_rejected` | PASSED |
| T21 | `test_image_validation.py` :: `test_corrupt_image_rejected` | PASSED |
| T22 | `test_image_validation.py` :: `test_truncated_png_rejected` | PASSED |
| T23 | `test_image_validation.py` :: `test_oversized_upload_rejected` | PASSED |
| T24 | `test_image_validation.py` :: `test_large_image_is_downscaled_not_upscaled` | PASSED |
| T25 | `test_prediction.py` :: `test_prediction_output_format_and_confidence_range` | PASSED |
| T26 | `test_prediction.py` :: `test_missing_hand_gives_no_hand_status` | PASSED |
| T27 | `test_prediction.py` :: `test_threshold_controls_status` | PASSED |
| T28 | `test_prediction.py` :: `test_wrong_feature_dimension_rejected` | PASSED |
| T29 | `test_prediction.py` :: `test_models_reach_high_accuracy_on_separable_synthetic_data` | PASSED |
| T30 | `test_prediction.py` :: `test_numpy_mlp_probabilities_sum_to_one_and_match_manual_forward` | PASSED |
| T31 | `test_prediction.py` :: `test_keras_backend_without_tensorflow_gives_clear_error` | PASSED |
| T32 | `test_prediction.py` :: `test_keras_ann_trains_and_numpy_export_matches` | SKIPPED |
| T33 | `test_prediction.py` :: `test_model_save_and_load_roundtrip` | PASSED |
| T34 | `test_prediction.py` :: `test_missing_model_raises_helpful_error` | PASSED |
| T35 | `test_prediction.py` :: `test_feature_dim_mismatch_detected` | PASSED |
| T36 | `test_prediction.py` :: `test_model_selection_uses_validation_and_breaks_ties_by_speed` | PASSED |
| T37 | `test_prediction.py` :: `test_evaluate_model_reports_all_metrics` | PASSED |
| T38 | `test_prediction.py` :: `test_full_training_pipeline_writes_loadable_artifacts` | PASSED |
| T39 | `test_prediction.py` :: `test_results_loading_missing_and_empty` | PASSED |
| T40 | `test_prediction.py` :: `test_service_reports_no_hand_without_predicting` | PASSED |
| T41 | `test_prediction.py` :: `test_service_end_to_end_with_stub_detector` | PASSED |
| T42 | `test_prediction.py` :: `test_smoother_ignores_single_frame_flicker` | PASSED |
| T43 | `test_prediction.py` :: `test_smoother_requires_agreement_and_confidence` | PASSED |
| T44 | `test_prediction.py` :: `test_smoother_resets_when_hand_disappears` | PASSED |
| T45 | `test_prediction.py` :: `test_auto_capture_fires_once_per_hold_and_needs_release` | PASSED |
| T46 | `test_prediction.py` :: `test_auto_capture_respects_cooldown_and_letter_change` | PASSED |
| T47 | `test_preprocessing.py` :: `test_missing_dataset_raises_helpful_error` | PASSED |
| T48 | `test_preprocessing.py` :: `test_empty_dataset_folder_raises` | PASSED |
| T49 | `test_preprocessing.py` :: `test_valid_dataset_is_counted_and_missing_classes_reported` | PASSED |
| T50 | `test_preprocessing.py` :: `test_extraction_handles_no_hand_images` | PASSED |
| T51 | `test_preprocessing.py` :: `test_extraction_counts_unreadable_files` | PASSED |
| T52 | `test_preprocessing.py` :: `test_features_roundtrip_and_missing_file` | PASSED |
| T53 | `test_preprocessing.py` :: `test_summary_flags_low_detection_and_missing` | PASSED |
| T54 | `test_preprocessing.py` :: `test_label_encoding_roundtrip` | PASSED |
| T55 | `test_preprocessing.py` :: `test_deduplicate_features` | PASSED |
| T56 | `test_preprocessing.py` :: `test_split_is_stratified_disjoint_and_reproducible` | PASSED |
| T57 | `test_preprocessing.py` :: `test_split_with_groups_keeps_groups_together` | PASSED |
| T58 | `test_preprocessing.py` :: `test_split_rejects_tiny_class` | PASSED |
| T59 | `test_sentence_builder.py` :: `test_forming_words_and_spaces` | PASSED |
| T60 | `test_sentence_builder.py` :: `test_no_leading_or_double_space` | PASSED |
| T61 | `test_sentence_builder.py` :: `test_invalid_letters_rejected` | PASSED |
| T62 | `test_sentence_builder.py` :: `test_delete_last_character` | PASSED |
| T63 | `test_sentence_builder.py` :: `test_clear_sentence` | PASSED |
| T64 | `test_sentence_builder.py` :: `test_manual_edit_replaces_text` | PASSED |
| T65 | `test_sentence_builder.py` :: `test_speech_rejects_empty_text[]` | PASSED |
| T66 | `test_sentence_builder.py` :: `test_speech_rejects_empty_text[   ]` | PASSED |
| T67 | `test_sentence_builder.py` :: `test_speech_rejects_empty_text[None]` | PASSED |
| T68 | `test_sentence_builder.py` :: `test_speech_rejects_empty_text[\n\t]` | PASSED |
| T69 | `test_sentence_builder.py` :: `test_speech_component_escapes_script_breakout` | PASSED |

## Manual end-to-end tests (NOT yet run)

These need a browser, a webcam, Streamlit and a trained model, none of which exist in the build sandbox.
Run them locally and fill in the last column.

| ID | Steps | Expected | Actual / Status |
|---|---|---|---|
| M01 | `streamlit run app.py` | App opens, sidebar shows 7 pages | NOT RUN |
| M02 | Live Recognition -> START -> allow camera | Video appears, landmarks drawn over hand | NOT RUN |
| M03 | Remove hand from view | "No hand detected" shown, letter cleared | NOT RUN |
| M04 | Hold a sign steady | Letter and confidence appear and stay stable | NOT RUN |
| M05 | Press Capture letter once per sign | One letter appended; holding does not repeat it | NOT RUN |
| M06 | Enable auto-capture, hold 1.2 s | Exactly one letter added until hand is removed | NOT RUN |
| M07 | Sentence Builder: Speak / Stop / Copy | Browser speaks / stops / copies the text | NOT RUN |
| M08 | Upload JPG, PNG; try .gif and a renamed .txt | Prediction for valid; clear error for invalid | NOT RUN |
| M09 | Model Performance page | Charts match `results/metrics.json` | NOT RUN |
| M10 | Resize browser to phone width | No horizontal scroll, controls usable | NOT RUN |
| M11 | Deployed URL: repeat M02-M09 | All behave as locally | NOT RUN |

---
## Upgrade verification (accounts / number mode / practice / analytics / themes)

Run where: Linux sandbox, Python 3.13, **without** Streamlit, streamlit-webrtc, Plotly, SQLAlchemy, bcrypt or TensorFlow.

**Result: 124 passed, 3 skipped, 0 failed** (`python -m pytest`).

| Area | Verified here | Not verified here |
|---|---|---|
| Validation rules (name, username, email, password incl. Unicode and 72-byte limit) | Pass (`test_auth_validation.py`) | |
| Registration, duplicate prevention, bcrypt hashing, login, lockout, remember token, password change, profile update | Tests written (`test_auth_service.py`) | **Skipped: needs `sqlalchemy` + `bcrypt`. Run on your machine.** |
| Settings persistence, history save/skip, per-user data separation, practice records | Tests written (`test_user_data.py`) | **Skipped: needs `sqlalchemy` + `bcrypt`.** |
| Practice question logic, answer checking, summaries | Pass | |
| Reference poses (medoid from real samples, SVG output) | Pass | |
| Analytics aggregation (incl. empty data) | Pass | |
| Number mode isolation, no overwrite of alphabet files, `--overwrite` guard, digit class validation | Pass | Real numeral dataset never seen |
| Templates, escaping, speech component, CSS/JS/HTML separation, removed pages/footer | Pass | |
| Light and dark palette: WCAG AA text contrast (4.5:1), meter 3:1, same variables in both themes | Pass | |
| Static visual check: login layout + illustration, cards, prediction card, feedback, pose drawing in both themes, no horizontal overflow at 390 px | Rendered in Chromium from the real templates and CSS | Not rendered inside Streamlit |
| Streamlit pages, sidebar, navigation, login flow, cookie, camera, charts, dark-mode overrides of Streamlit widgets | `py_compile` only | **Never run.** Manual checks below. |

### Manual checks to run (all NOT RUN)
| ID | Steps | Expected |
|---|---|---|
| U01 | Start app signed out | Only the peach Login page; no sidebar; no Deploy/menu |
| U02 | Register with a weak password / duplicate email | Specific error messages, nothing created |
| U03 | Register, then log in | Lands on Home; "Hii, <username>" |
| U04 | Wrong password 5 times | Account locked message |
| U05 | Tick Remember me, log in, close and reopen the browser tab | Still signed in; Logout then reopen -> signed out |
| U06 | Toggle Dark mode in the sidebar; reload | Theme persists; every page readable (inputs, tabs, select boxes, expanders, tables, charts) |
| U07 | Recognition -> Alphabet Mode -> START camera -> add letters | Letter/confidence update; Add/Space/Undo/Clear work; history is stored |
| U08 | Recognition -> Number Mode before training | "Model not trained yet" setup screen with the commands |
| U09 | Practice: start, check a correct and an incorrect sign, finish | Feedback correct; summary shown; Analytics reflects it |
| U10 | Settings: change speech speed/language, switch off "Save recognition history", save | Applied (speech buttons, no new history rows) |
| U11 | Register a second user | Sees none of the first user's history |
| U12 | Phone width | No horizontal scroll; login illustration hidden; sidebar usable |
