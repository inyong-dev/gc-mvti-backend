"""MVTI Flask 백엔드 애플리케이션 진입점.

Flask 앱을 생성하고 라우트를 등록한다.
실행: ``python app.py``
"""
from __future__ import annotations

from flask import Flask, jsonify
from flask_cors import CORS

from config import config
from src.routes.recommendation import recommendation_bp


def create_app() -> Flask:
    """Flask 애플리케이션 팩토리.

    테스트에서 독립된 앱 인스턴스를 만들 수 있도록 팩토리 패턴을 사용한다.
    """
    app = Flask(__name__)
    app.config["DEBUG"] = config.debug

    # Vue 프론트엔드와의 통신을 위한 CORS 허용
    CORS(app)

    # 추천/평점 관련 API 블루프린트 등록 (URL prefix: /api)
    app.register_blueprint(recommendation_bp, url_prefix="/api")

    @app.get("/health")
    def health():
        """헬스 체크. 배포 환경/로드 밸런서가 서버 상태를 확인하는 용도."""
        return jsonify(status="ok"), 200

    return app


app = create_app()


if __name__ == "__main__":
    # 개발 서버 실행 (프로덕션에서는 gunicorn/uwsgi 사용 권장)
    app.run(host=config.host, port=config.port, debug=config.debug)
