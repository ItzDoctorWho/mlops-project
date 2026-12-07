pipeline {
    agent any // Exécuter sur Jenkins lui-même

    stages {
        stage('Installer') {
            steps {
                // Un venv propre à chaque build, comme sur GitHub Actions
                sh '''
                    python3 -m venv venv
                    . venv/bin/activate
                    pip install -r requirements.txt -r requirements-dev.txt
                '''
            }
        }

        stage('Entraîner') {
            steps {
                sh '. venv/bin/activate && python train_ci.py'
            }
        }

        stage('Tester') {
            steps {
                sh '. venv/bin/activate && pytest test_ci.py -v'
            }
        }

        stage('Image') {
            steps {
                // Ne s'exécute que si les étapes précédentes sont vertes
                sh 'docker build -t churn-api:jenkins .'
            }
        }
    }
}