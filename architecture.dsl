workspace "OSTI Segment" "PDF segmentation microservice for soccer coaching session plans" {

    model {
        coach = person "Coaching Analyst" "Uploads coaching PDFs for spatial analysis and text extraction"

        ostiSegment = softwareSystem "OSTI Segment" "Pre-semantic PDF segmentation microservice" {
            api = container "FastAPI App" "REST API: POST /segment, GET /health" "Python, FastAPI, Uvicorn"
            orchestrator = container "Pipeline Orchestrator" "Coordinates the four-stage segmentation pipeline" "Python"
            pdfProcessor = container "PDF Processor" "Renders pages at target DPI, extracts text blocks with bounding boxes" "PyMuPDF"
            segmenter = container "Drill Segmenter" "Identifies drill regions per page using VLM analysis with image-based fallback" "Python, VLM"
            textExtractor = container "Text Extractor" "Collects native PDF text, detects text boxes via image processing, OCRs each box via VLM" "Python, VLM"
            textboxDetector = container "Text Box Detector" "Detects bright rectangular text boxes in diagram crops using thresholding, erosion, and connected-component analysis" "NumPy, Pillow"
            diagramCropper = container "Diagram Cropper" "Isolates drill diagram images from page renders" "Pillow"
            config = container "Settings" "Environment-driven configuration via pydantic-settings" "Pydantic Settings"
            vlmBackend = container "VLM Backend" "Abstraction layer for vision-language model calls" "httpx"
            debugArtifacts = container "Debug Artifacts" "Saves page images, segmentation overlays, and text dumps to disk" "Pillow"
        }

        ollama = softwareSystem "Ollama" "Local VLM inference server hosting vision-language models" "External"
        ostiParse = softwareSystem "OSTI Parse" "Downstream text parsing service (consumes SegmentationResponse)" "External"
        ostiRender = softwareSystem "OSTI Render" "Downstream visualization service (consumes SegmentationResponse)" "External"

        coach -> ostiSegment "Uploads coaching PDF" "HTTP multipart/form-data"
        coach -> api "Uploads PDF via POST /segment" "HTTP multipart/form-data"
        ostiSegment -> ollama "Sends images for segmentation and OCR" "HTTP/JSON"
        ostiParse -> ostiSegment "Consumes SegmentationResponse" "HTTP/JSON"
        ostiRender -> ostiSegment "Consumes SegmentationResponse with images" "HTTP/JSON"

        api -> orchestrator "Delegates PDF processing" "async function call"
        api -> vlmBackend "Creates backend at startup" "function call"
        api -> config "Reads settings" "import"
        orchestrator -> pdfProcessor "Stage 1: Render pages" "function call"
        orchestrator -> segmenter "Stage 2: Identify drill regions" "async function call"
        orchestrator -> textExtractor "Stage 3: Extract text per drill" "async function call"
        orchestrator -> diagramCropper "Stage 4: Crop diagram images" "function call"
        orchestrator -> debugArtifacts "Saves artifacts when debug enabled" "function call"
        segmenter -> vlmBackend "VLM page segmentation" "async"
        textExtractor -> vlmBackend "VLM diagram OCR" "async"
        textExtractor -> textboxDetector "Detect text boxes in diagram crop" "function call"
        textExtractor -> diagramCropper "Crops diagram for OCR input" "function call"
        vlmBackend -> ollama "POST /api/chat with image" "HTTP/JSON"

        production = deploymentEnvironment "Docker Compose" {
            deploymentNode "Host Machine" "Windows or DGX" "NVIDIA GPU" {
                deploymentNode "Docker Engine" "Container runtime" "Docker" {
                    deploymentNode "ollama" "VLM inference" "ollama/ollama:latest" {
                        ollamaInstance = softwareSystemInstance ollama
                    }
                    deploymentNode "segment" "Segmentation service" "python:3.12-slim or nvcr.io/nvidia/pytorch" {
                        apiInstance = containerInstance api
                    }
                }
            }
        }
    }

    views {
        systemContext ostiSegment "SystemContext" {
            include *
            autoLayout
        }

        container ostiSegment "Container" {
            include *
            autoLayout
        }

        dynamic ostiSegment "Pipeline" {
            coach -> api "Upload PDF via POST /segment"
            api -> orchestrator "Pass PDF bytes and settings"
            orchestrator -> pdfProcessor "Render pages at 300 DPI"
            orchestrator -> segmenter "Identify drill regions per page"
            segmenter -> vlmBackend "Send page image for analysis"
            vlmBackend -> ollama "VLM segmentation request"
            orchestrator -> textExtractor "Extract text per drill"
            textExtractor -> diagramCropper "Crop diagram region"
            textExtractor -> textboxDetector "Detect text boxes in crop"
            textExtractor -> vlmBackend "Send each text box for OCR"
            autoLayout
        }

        deployment ostiSegment "Docker Compose" "Deployment" {
            include *
            autoLayout
        }

        styles {
            element "Person" {
                shape Person
                background #08427B
                color #ffffff
            }
            element "Software System" {
                background #1168BD
                color #ffffff
            }
            element "External" {
                background #999999
                color #ffffff
            }
            element "Container" {
                background #438DD5
                color #ffffff
            }
            element "Component" {
                background #85BBF0
                color #000000
            }
            relationship "Relationship" {
                color #707070
            }
        }
    }

}
