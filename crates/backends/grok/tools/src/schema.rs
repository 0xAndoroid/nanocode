use serde_json::{Value, json};

pub const NAMES: [&str; 6] = [
    "run_terminal_command",
    "read_file",
    "search_replace",
    "list_dir",
    "grep",
    "todo_write",
];

pub const MEDIA_NAMES: [&str; 4] = [
    "image_gen",
    "image_edit",
    "image_to_video",
    "reference_to_video",
];

pub const RUN_TERMINAL_COMMAND_DESCRIPTION: &str = r#"Run a bash command and return its output.

Usage notes:
  - You can specify an optional block_until_ms in milliseconds (default 30000ms, up to 300000ms), or timeout (default 120000ms).
  - Set block_until_ms to 0 or is_background to true to run a command in the background without killing it when the wait window elapses.
  - If the output exceeds 20000 characters, the middle is truncated so you keep the beginning and end.
  - Check the reported exit status line (`exit: <code>`) at the top of the output."#;

pub const READ_FILE_DESCRIPTION: &str = r#"Read a file.

Usage:
- The target_file parameter can be a relative path in the workspace or an absolute path
- By default, it reads up to 1000 lines starting from the beginning of the file (SKILL.md, AGENTS.md/CLAUDE.md, and .md files under a skills directory are always returned whole; offset and limit are ignored for them)
- Line numbers (1-based) appear as anchors in the format LINE_NUMBER→LINE_CONTENT on the first returned line and on every 10th line of the file; the lines in between show content only. Count from the nearest anchor when referring to a specific line
- This tool can read PDF files (.pdf) and image files (e.g. PNG, JPG, GIF, WebP).
- When reading an image file the contents are presented visually as this tool uses multimodal LLMs."#;

pub const SEARCH_REPLACE_DESCRIPTION: &str = r#"Replace an exact string in a file.

- `read_file` prefixes each line with "LINE_NUMBER→". That prefix is not part of the file: match only what comes after the →, with its exact indentation.
- `old_string` must match exactly one place in the file. If it appears more than once, add surrounding lines to make it unique, or set `replace_all` to change every occurrence (handy for renaming an identifier).
- To create a new file, set `old_string` to an empty string."#;

pub const LIST_DIR_DESCRIPTION: &str = r#"Lists files and directories in a given path.
The 'target_directory' parameter can be relative to the workspace root or absolute.

Other details:
    - The result does not display dot-files and dot-directories.
    - Respects .gitignore patterns (files/directories ignored by git are not shown).
    - Large directories are summarized with file counts and extension breakdowns instead of listing all files."#;

pub const GREP_DESCRIPTION: &str = r#"Search file contents with regular expressions (ripgrep).

- Full regex syntax, so escape literal special characters: `functionCall\(`, or `interface\{\}` to find interface{} in Go.
- Pass pattern as a raw regex string — no surrounding quotes.
- Respects .gitignore unless you pass a broad glob like '--glob *'.
- Only filter by 'type' or 'glob' when you are sure of the file type; import paths may not match source file types (.js vs .ts).
- Output is ripgrep-style: ':' marks match lines, '-' marks context lines, grouped by file. Large results are capped and report "at least" counts."#;

pub const TODO_WRITE_DESCRIPTION: &str = r#"Create and manage a structured task list. The user sees this list live — it is your primary way to show progress.

Use for any task with 3+ steps. Skip for trivial single-step work."#;

pub const IMAGE_GEN_DESCRIPTION: &str = r#"Generate a new image from a text prompt and save it to the workspace under images/.

Usage:
- Provide a detailed text prompt describing the desired image.
- Optionally specify aspect_ratio (defaults to "auto").
- Saves the generated image to <workspace>/images/<n>.<ext> and returns the saved path along with the image for visual inspection."#;

pub const IMAGE_EDIT_DESCRIPTION: &str = r#"Edit or compose images using one or more input images and a text prompt, saving the result to the workspace under images/.

Usage:
- Provide a prompt describing the edits or composition.
- Provide image as a non-empty array of workspace paths or data:image/...;base64,... URLs (each local image must be at most 400 KiB).
- Optionally specify aspect_ratio (defaults to "auto").
- Saves the edited image to <workspace>/images/<n>.<ext> and returns the saved path along with the image for visual inspection."#;

pub const IMAGE_TO_VIDEO_DESCRIPTION: &str = r#"Generate a video from an input image and an optional prompt, saving the MP4 to the workspace under videos/.

Usage:
- Provide image as a workspace path, HTTPS URL, or base64 data URL.
- Optionally provide prompt, duration (6 or 10 seconds), and resolution_name ("480p" or "720p", default "480p").
- Saves the generated video to <workspace>/videos/<n>.mp4."#;

pub const REFERENCE_TO_VIDEO_DESCRIPTION: &str = r#"Generate a video guided by reference images, optional first/last frames, keyframes, and voices, saving the MP4 to the workspace under videos/.

Usage:
- Provide prompt and aspect_ratio (one of 1:1, 16:9, 9:16, 4:3, 3:4, 3:2, 2:3).
- Optionally provide images (up to 14), first_frame, last_frame, keyframes (up to 4 of {image, timestamp_s} with 0 < timestamp_s < duration), voices (up to 3), duration (1..=15, default 6), and resolution_name ("480p" or "720p", default "480p").
- Saves the generated video to <workspace>/videos/<n>.mp4."#;

#[must_use]
pub fn description(name: &str) -> Option<&'static str> {
    match name {
        "run_terminal_command" => Some(RUN_TERMINAL_COMMAND_DESCRIPTION),
        "read_file" => Some(READ_FILE_DESCRIPTION),
        "search_replace" => Some(SEARCH_REPLACE_DESCRIPTION),
        "list_dir" => Some(LIST_DIR_DESCRIPTION),
        "grep" => Some(GREP_DESCRIPTION),
        "todo_write" => Some(TODO_WRITE_DESCRIPTION),
        "image_gen" => Some(IMAGE_GEN_DESCRIPTION),
        "image_edit" => Some(IMAGE_EDIT_DESCRIPTION),
        "image_to_video" => Some(IMAGE_TO_VIDEO_DESCRIPTION),
        "reference_to_video" => Some(REFERENCE_TO_VIDEO_DESCRIPTION),
        _ => None,
    }
}

#[must_use]
pub fn parameters(name: &str) -> Option<Value> {
    match name {
        "run_terminal_command" => Some(json!({
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The bash command to run."
                },
                "description": {
                    "type": "string",
                    "description": "One sentence explanation as to why this command needs to be run and how it contributes to the goal."
                },
                "block_until_ms": {
                    "type": "integer",
                    "description": "How long to block and wait for the command to complete (in milliseconds). Defaults to 30000ms. Pass 0 to run in the background."
                },
                "timeout": {
                    "type": "integer",
                    "default": 120000,
                    "description": "Optional timeout in milliseconds (defaults to 120000ms, capped at 300000ms)."
                },
                "is_background": {
                    "type": "boolean",
                    "description": "If true, leave the command running in the background instead of killing it after the initial wait window."
                }
            },
            "required": ["command", "description"]
        })),
        "read_file" => Some(json!({
            "type": "object",
            "properties": {
                "target_file": {
                    "type": "string",
                    "description": "The path of the file to read. You can use either a relative path in the workspace or an absolute path. If an absolute path is provided, it will be preserved as is."
                },
                "offset": {
                    "type": "integer",
                    "default": 1,
                    "description": "The line number to start reading from. Only provide if the file is too large to read at once."
                },
                "limit": {
                    "type": "integer",
                    "description": "The number of lines to read. Only provide if the file is too large to read at once."
                },
                "pages": {
                    "type": "string",
                    "description": "Page range for PDF files (e.g. '1-5', '3', '10-'). Ignored for non-PDF files."
                },
                "format": {
                    "type": "string",
                    "description": "Output format for PDF files ('image' or 'text'). Ignored for non-PDF files."
                }
            },
            "required": ["target_file"]
        })),
        "search_replace" => Some(json!({
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "The path to the file to modify. You can use either a relative path in the workspace or an absolute path."
                },
                "old_string": {
                    "type": "string",
                    "description": "The text to replace"
                },
                "new_string": {
                    "type": "string",
                    "description": "The text to replace it with (must be different from old_string)"
                },
                "replace_all": {
                    "type": "boolean",
                    "default": false,
                    "description": "Replace all occurrences of old_string (default false)"
                }
            },
            "required": ["file_path", "old_string", "new_string"]
        })),
        "list_dir" => Some(json!({
            "type": "object",
            "properties": {
                "target_directory": {
                    "type": "string",
                    "description": "Path to directory to list contents of, relative to the workspace root or absolute."
                }
            },
            "required": ["target_directory"]
        })),
        "grep" => Some(json!({
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "The regular expression pattern to search for in file contents (rg --regexp)"
                },
                "path": {
                    "type": "string",
                    "description": "File or directory to search in (rg pattern -- PATH). Defaults to workspace path."
                },
                "glob": {
                    "type": "string",
                    "description": r#"Glob pattern (rg --glob GLOB -- PATH) to filter files (e.g. "*.js", "*.{ts,tsx}")."#
                },
                "-B": {
                    "type": "integer",
                    "description": "Number of lines to show before each match (rg -B)."
                },
                "-A": {
                    "type": "integer",
                    "description": "Number of lines to show after each match (rg -A)."
                },
                "-C": {
                    "type": "integer",
                    "description": "Number of lines to show before and after each match (rg -C)."
                },
                "-i": {
                    "type": "boolean",
                    "description": "Case insensitive search (rg -i)."
                },
                "type": {
                    "type": "string",
                    "description": "File type to search (rg --type). Common types: js, py, rust, go, java, etc."
                },
                "output_mode": {
                    "type": "string",
                    "enum": ["content", "files_with_matches", "count"],
                    "default": "content",
                    "description": "Output mode: 'content' shows matching lines, 'files_with_matches' shows only matching file paths (-l), 'count' shows match counts per file (-c)."
                },
                "head_limit": {
                    "type": "integer",
                    "description": "Limit output to first N lines/entries."
                },
                "multiline": {
                    "type": "boolean",
                    "description": "Enable multiline mode where . matches newlines (rg -U --multiline-dotall)."
                }
            },
            "required": ["pattern"]
        })),
        "todo_write" => Some(json!({
            "type": "object",
            "properties": {
                "merge": {
                    "type": "boolean",
                    "default": true,
                    "description": "Optional. When true (default), merges the provided todos into the existing list by id — send only the items you are changing, and to flip status without changing content send just id + status. When false, the provided todos replace the existing list."
                },
                "todos": {
                    "type": "array",
                    "description": "Array of todo items to write to the workspace",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {
                                "type": "string",
                                "description": "Unique identifier for the todo item"
                            },
                            "content": {
                                "type": "string",
                                "description": "The description/content of the todo item"
                            },
                            "status": {
                                "type": "string",
                                "enum": ["pending", "in_progress", "completed", "cancelled"],
                                "description": "The status of the todo item: pending, in_progress, completed, or cancelled"
                            }
                        },
                        "required": ["id"]
                    }
                }
            },
            "required": ["todos"]
        })),
        "image_gen" => Some(json!({
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Text prompt describing the image to generate."
                },
                "aspect_ratio": {
                    "type": "string",
                    "default": "auto",
                    "description": "Desired aspect ratio (e.g. 'auto', '1:1', '16:9', '9:16', '4:3', '3:4'). Defaults to 'auto'."
                }
            },
            "required": ["prompt"]
        })),
        "image_edit" => Some(json!({
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Text prompt describing how to edit or combine the input image(s)."
                },
                "image": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "string"
                    },
                    "description": "Non-empty list of input image workspace paths or data:image/...;base64,... URLs (each <= 400 KiB raw)."
                },
                "aspect_ratio": {
                    "type": "string",
                    "default": "auto",
                    "description": "Desired aspect ratio for the edited image. Defaults to 'auto'."
                }
            },
            "required": ["prompt", "image"]
        })),
        "image_to_video" => Some(json!({
            "type": "object",
            "properties": {
                "image": {
                    "type": "string",
                    "description": "Input image workspace path, HTTPS URL, or base64 data URL."
                },
                "prompt": {
                    "type": "string",
                    "description": "Optional motion or scene prompt for the video."
                },
                "duration": {
                    "type": "integer",
                    "enum": [6, 10],
                    "description": "Optional video duration in seconds (6 or 10)."
                },
                "resolution_name": {
                    "type": "string",
                    "enum": ["480p", "720p"],
                    "default": "480p",
                    "description": "Output video resolution ('480p' or '720p'). Defaults to '480p'."
                }
            },
            "required": ["image"]
        })),
        "reference_to_video" => Some(json!({
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Text prompt describing the video to generate."
                },
                "images": {
                    "type": "array",
                    "maxItems": 14,
                    "items": {
                        "type": "string"
                    },
                    "description": "Optional reference images (up to 14): workspace paths, HTTPS URLs, or base64 data URLs."
                },
                "first_frame": {
                    "type": "string",
                    "description": "Optional first frame image (workspace path, HTTPS URL, or data URL)."
                },
                "last_frame": {
                    "type": "string",
                    "description": "Optional last frame image (workspace path, HTTPS URL, or data URL)."
                },
                "keyframes": {
                    "type": "array",
                    "maxItems": 4,
                    "items": {
                        "type": "object",
                        "properties": {
                            "image": {
                                "type": "string",
                                "description": "Keyframe image path, HTTPS URL, or data URL."
                            },
                            "timestamp_s": {
                                "type": "number",
                                "description": "Keyframe timestamp in seconds (strictly between 0 and duration)."
                            }
                        },
                        "required": ["image", "timestamp_s"]
                    },
                    "description": "Optional intermediate keyframes (up to 4)."
                },
                "voices": {
                    "type": "array",
                    "maxItems": 3,
                    "items": {
                        "type": "string"
                    },
                    "description": "Optional reference voices (up to 3): workspace paths, HTTPS URLs, or data URLs."
                },
                "aspect_ratio": {
                    "type": "string",
                    "enum": ["1:1", "16:9", "9:16", "4:3", "3:4", "3:2", "2:3"],
                    "description": "Output aspect ratio (required)."
                },
                "duration": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 15,
                    "default": 6,
                    "description": "Video duration in seconds (1..=15, default 6)."
                },
                "resolution_name": {
                    "type": "string",
                    "enum": ["480p", "720p"],
                    "default": "480p",
                    "description": "Output video resolution ('480p' or '720p'). Defaults to '480p'."
                }
            },
            "required": ["prompt", "aspect_ratio"]
        })),
        _ => None,
    }
}
