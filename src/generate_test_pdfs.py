"""
DocMind AI — Non-sensitive PDF Test Document Generator
Generates Aurora (doc_a.pdf) and Beacon (doc_b.pdf) with valid PDF 1.4 syntax.
"""

def _build_page_stream(title, lines):
    stream_content = "BT\n/F1 12 Tf\n50 750 Td\n"
    clean_title = title.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream_content += f"({clean_title}) Tj\n0 -20 Td\n"
    for line in lines:
        clean = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream_content += f"({clean}) Tj\n0 -16 Td\n"
    stream_content += "ET"
    return stream_content.encode("latin-1")


def generate_multipage_pdf(pages):
    """Generate valid multi-page PDF 1.4 bytes from a list of (title, lines) tuples."""
    objects = [b"", b""]  # placeholders for 1 (Catalog) and 2 (Pages)
    page_obj_nums = []

    for title, lines in pages:
        stream_bytes = _build_page_stream(title, lines)
        page_num = len(objects) + 1
        content_num = len(objects) + 2
        font_num = len(objects) + 3
        page_obj_nums.append(page_num)

        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Contents {content_num} 0 R /Resources << /Font << /F1 {font_num} 0 R >> >> >>".encode("ascii")
        )
        objects.append(
            b"<< /Length " + str(len(stream_bytes)).encode("ascii")
            + b" >>\nstream\n" + stream_bytes + b"\nendstream"
        )
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    kids = " ".join(f"{n} 0 R" for n in page_obj_nums)
    objects[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_obj_nums)} >>".encode("ascii")

    pdf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    xref = [0]
    for i, obj in enumerate(objects, 1):
        xref.append(len(pdf))
        pdf.extend(f"{i} 0 obj\n".encode("ascii"))
        pdf.extend(obj)
        pdf.extend(b"\nendobj\n")

    startxref = len(pdf)
    pdf.extend(b"xref\n0 " + str(len(xref)).encode("ascii") + b"\n")
    pdf.extend(b"0000000000 65535 f \n")
    for offset in xref[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    pdf.extend(b"trailer\n<< /Size " + str(len(xref)).encode("ascii") + b" /Root 1 0 R >>\nstartxref\n")
    pdf.extend(str(startxref).encode("ascii") + b"\n%%EOF\n")
    return bytes(pdf)


def generate_minimal_pdf(title, lines):
    """Generate minimal valid PDF 1.4 byte content with raw text streams."""
    return generate_multipage_pdf([(title, lines)])


if __name__ == "__main__":
    from pathlib import Path
    data_dir = Path(__file__).resolve().parent.parent / "data" / "test_pdfs"
    data_dir.mkdir(parents=True, exist_ok=True)

    doc_a_bytes = generate_minimal_pdf(
        "Project Aurora Specifications",
        [
            "Unique Identifier: AURORA-729",
            "Project Aurora is an enterprise analytics platform.",
            "Aurora was built using the Django web framework.",
            "The primary database for Aurora is PostgreSQL.",
            "Authentication is handled via OAuth2 and Redis caching.",
            "Development lead for Aurora is Dr. Elena Rostova.",
        ]
    )
    (data_dir / "doc_a_aurora.pdf").write_bytes(doc_a_bytes)
    print("Created:", data_dir / "doc_a_aurora.pdf")

    doc_b_bytes = generate_minimal_pdf(
        "Project Beacon Specifications",
        [
            "Unique Identifier: BEACON-418",
            "Project Beacon is an IoT telemetry management system.",
            "Beacon was engineered using the Laravel web framework.",
            "The backend relational database for Beacon is MySQL.",
            "Telemetry processing in Beacon utilizes RabbitMQ queues.",
            "Development lead for Beacon is Marcus Vance.",
        ]
    )
    (data_dir / "doc_b_beacon.pdf").write_bytes(doc_b_bytes)
    print("Created:", data_dir / "doc_b_beacon.pdf")

    nimbus_bytes = generate_multipage_pdf([
        (
            "Nimbus Cloud Platform - Architecture Overview",
            [
                "Document Code: NIMBUS-301",
                "Nimbus Cloud is a multi-region container orchestration platform built for enterprise workloads.",
                "Core Infrastructure",
                "Control planes run on Kubernetes 1.31 with Cilium eBPF kernel networking for low-latency routing.",
                "Cluster provisioning, node pools, and VPC peering are automated declaratively via Terraform 1.9.",
                "Stateful metadata is persisted in CockroachDB replicated across three independent availability zones.",
                "Ingress gateway routing uses Envoy Proxy with strict mutual TLS 1.3 certificate enforcement.",
                "All control plane services are implemented primarily in Go and Rust for predictable memory use.",
                "Observability Pipeline",
                "Cluster and pod metrics are scraped every 15 seconds by Prometheus and visualized inside Grafana dashboards.",
                "Distributed service traces follow OpenTelemetry OTLP gRPC standards exported to Tempo storage.",
                "Structured JSON application logs are indexed in OpenSearch with a 30-day hot retention window.",
                "Synthetic health probes verify regional ingress endpoints every 10 seconds from external regions.",
            ],
        ),
        (
            "Nimbus Cloud Platform - Security and Compliance",
            [
                "Identity and Secret Management",
                "Workload identities rely on SPIFFE SVID short-lived cryptographic certificates rotated every hour.",
                "Application secrets and database credentials are stored inside HashiCorp Vault with hardware HSM sealing.",
                "Continuous container image vulnerability scanning blocks critical CVEs inside CI/CD release gates.",
                "Immutable audit trails are streamed to write-once S3 Object Lock buckets for compliance verification.",
                "Role-based access control enforces least-privilege policies across tenant namespaces and cluster admins.",
                "Disaster Recovery Targets",
                "Nimbus enforces a strict Recovery Time Objective (RTO) of 12 minutes during full region failover.",
                "The Recovery Point Objective (RPO) for transactional control-plane state is capped at 30 seconds.",
                "Automated chaos drills run monthly to validate multi-zone failover and backup restoration integrity.",
                "Dedicated cryptographic keys are rotated every 90 days without interrupting active tenant workloads.",
            ],
        ),
        (
            "Nimbus Cloud Platform - SLA and Operations",
            [
                "Availability Guarantees",
                "Production enterprise tier guarantees a 99.95% monthly uptime SLA backed by service credits.",
                "Automated blue-green canary rollouts pause immediately if HTTP 5xx error rate exceeds 0.5%.",
                "Scheduled maintenance windows occur only during off-peak Sunday UTC hours with zero-downtime draining.",
                "Incident Response and Support",
                "On-call incident response is led by the Platform Reliability Team with a 15-minute Sev-1 acknowledgment.",
                "Post-incident root cause reviews are published within 48 hours of service restoration.",
                "Capacity autoscalers pre-warm compute nodes whenever CPU utilization crosses 65% sustained.",
                "Dedicated enterprise tenants can pin workloads to isolated single-tenant bare-metal node groups.",
            ],
        ),
    ])
    (data_dir / "eval_nimbus_cloud.pdf").write_bytes(nimbus_bytes)
    print("Created:", data_dir / "eval_nimbus_cloud.pdf")

    solaris_bytes = generate_multipage_pdf([
        (
            "Solaris Analytics Engine - Data Ingestion",
            [
                "Document Code: SOLARIS-502",
                "Solaris is a real-time customer telemetry, event processing, and demand forecasting engine.",
                "Streaming Backbone",
                "High-throughput event streams enter the platform through partitioned Apache Kafka 3.8 topics.",
                "Stateful stream enrichment, session windowing, and deduplication jobs execute on Apache Flink.",
                "Schema evolution is governed by a central Confluent Schema Registry enforcing backward compatibility.",
                "Dead-letter queues capture malformed payloads for automated replay after parser hotfixes.",
                "Analytical Storage",
                "Aggregated time-series metrics are stored in ClickHouse columnar tables for sub-second slicing.",
                "Raw immutable event archives are compacted and written in Apache Parquet format on object storage.",
                "Partition pruning and materialized rollups reduce daily scan volume by more than 80 percent.",
                "Primary backend APIs for Solaris are written in Python using FastAPI and async workers.",
            ],
        ),
        (
            "Solaris Analytics Engine - Machine Learning Models",
            [
                "Forecasting and Anomaly Detection",
                "Production demand prediction models were trained using LightGBM and XGBoost gradient boosting.",
                "Experimental deep learning prototypes explored Temporal Fusion Transformers for multi-horizon curves.",
                "Low-latency feature serving at inference time uses Feast backed by Redis Enterprise clusters.",
                "Model lineage, hyperparameters, and evaluation metrics are tracked centrally with MLflow.",
                "Drift and Quality Monitoring",
                "Automated drift detectors compare live feature distributions against baseline windows using PSI.",
                "Shadow deployments evaluate candidate models against live traffic before promotion to production.",
                "Weekly retraining pipelines run via scheduled workflows when accuracy drops below 92%.",
                "Explainability summaries expose top SHAP feature attributions for enterprise analysts.",
            ],
        ),
        (
            "Solaris Analytics Engine - Governance and SLA",
            [
                "Privacy and Retention Policy",
                "Personal identifiers are tokenized via deterministic HMAC-SHA256 hashing prior to persistence.",
                "ClickHouse retention policies automatically purge granular raw events after exactly 90 days.",
                "Data export requests trigger asynchronous GDPR erasure workflows across Parquet archives.",
                "Access policies mask sensitive billing attributes for non-privileged analyst roles.",
                "Performance and Uptime SLA",
                "Solaris guarantees a 99.9% monthly ingestion uptime SLA for enterprise streaming pipelines.",
                "Query p95 latency target for interactive executive dashboards is strictly under 250 milliseconds.",
                "Backpressure throttling activates gracefully if downstream storage lag exceeds 5 seconds.",
                "Customer success engineers provide quarterly capacity reviews for high-volume accounts.",
            ],
        ),
    ])
    (data_dir / "eval_solaris_analytics.pdf").write_bytes(solaris_bytes)
    print("Created:", data_dir / "eval_solaris_analytics.pdf")
