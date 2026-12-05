"""
아이폰 카메라 페이지(HTTPS)용 인증서 만들기.

Safari 카메라는 HTTPS 페이지에서만 열리므로, 노트북에서 쓸 사설 인증서를 만든다.
  certs/ca.crt       아이폰에 설치할 인증서 (최초 1회 준비 페이지에서 받음)
  certs/server.crt   노트북 웹서버 인증서 (아이폰 핫스팟 주소 172.20.10.x 포함)
  certs/server.key   노트북 웹서버 비밀키 (외부에 공유하지 않음)

인증서가 없으면 아이폰 연결 시 자동으로 만든다. 다시 만들면 아이폰에도 새 ca.crt 를 다시 설치해야 한다.
"""

import datetime
import ipaddress
import logging
from pathlib import Path

logger = logging.getLogger("certs")


def make(cert_dir: Path):
    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID
    except ImportError as e:
        raise RuntimeError("인증서를 만들려면 cryptography 패키지가 필요합니다: pip install cryptography") from e

    cert_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.datetime.now(datetime.timezone.utc)

    ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Pothole Local CA"),
                         x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Pothole Project")])
    ca = (x509.CertificateBuilder().subject_name(ca_name).issuer_name(ca_name)
          .public_key(ca_key.public_key()).serial_number(x509.random_serial_number())
          .not_valid_before(now - datetime.timedelta(days=1)).not_valid_after(now + datetime.timedelta(days=3650))
          .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
          .add_extension(x509.KeyUsage(digital_signature=True, key_cert_sign=True, crl_sign=True,
                                       content_commitment=False, key_encipherment=False, data_encipherment=False,
                                       key_agreement=False, encipher_only=False, decipher_only=False), critical=True)
          .sign(ca_key, hashes.SHA256()))

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    sans = [x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
    sans += [x509.IPAddress(ipaddress.ip_address(f"172.20.10.{i}")) for i in range(1, 15)]
    cert = (x509.CertificateBuilder()
            .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "pothole-laptop")]))
            .issuer_name(ca_name).public_key(key.public_key()).serial_number(x509.random_serial_number())
            # 아이폰은 유효기간 825일을 넘는 서버 인증서를 거부한다
            .not_valid_before(now - datetime.timedelta(days=1)).not_valid_after(now + datetime.timedelta(days=820))
            .add_extension(x509.SubjectAlternativeName(sans), critical=False)
            .add_extension(x509.ExtendedKeyUsage([x509.oid.ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
            .sign(ca_key, hashes.SHA256()))

    pem = serialization.Encoding.PEM
    (cert_dir / "ca.crt").write_bytes(ca.public_bytes(pem))
    (cert_dir / "server.crt").write_bytes(cert.public_bytes(pem))
    (cert_dir / "server.key").write_bytes(key.private_bytes(pem, serialization.PrivateFormat.TraditionalOpenSSL,
                                                            serialization.NoEncryption()))
    logger.info(f"인증서를 새로 만들었습니다: {cert_dir} (아이폰에서 최초 1회 준비 페이지로 ca.crt 설치 필요)")
