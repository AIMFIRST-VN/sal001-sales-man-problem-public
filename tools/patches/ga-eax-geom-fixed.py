"""Patch tools/ga-eax (already explicit+seed patched): GEOM metric + FIXED_EDGES (one dummy node per fixed
edge, 0 to its two ends, BIG elsewhere), multi-tour seed file, checkpoint of the best every 50 generations."""
import sys
d = sys.argv[1]
def sub(f, old, new):
    p = f'{d}/{f}'; s = open(p).read()
    assert s.count(old) == 1, (f, old[:60]); open(p, 'w').write(s.replace(old, new))

sub('evaluator.cpp', '''  if( fExplicit )
    for( int i = 0; i < Ncity; ++i ) x[ i ] = y[ i ] = 0.0;''',
'''  if( fExplicit )
    for( int i = 0; i < Ncity; ++i ) x[ i ] = y[ i ] = 0.0;
  /* patch: FIXED_EDGES_SECTION -> one dummy node per fixed edge (a,b): 0 to a and b, BIG to all else */
  int nReal = Ncity, nFix = 0;
  int *fa = new int [ Ncity ], *fb = new int [ Ncity ];
  if( !fExplicit ){
    while( fscanf( fp, "%s", word ) != EOF ){
      if( strcmp( word, "FIXED_EDGES_SECTION" ) == 0 ){
        int a, b;
        while( fscanf( fp, "%d", &a ) == 1 && a != -1 ){
          if( fscanf( fp, "%d", &b ) != 1 ){ printf( "fixed edge read error\\n" ); exit( 1 ); }
          fa[ nFix ] = a - 1; fb[ nFix ] = b - 1; ++nFix;
        }
        break;
      }
    }
    if( nFix > 0 ){
      double *nx = new double [ nReal + nFix ], *ny = new double [ nReal + nFix ];
      for( int i = 0; i < nReal; ++i ){ nx[ i ] = x[ i ]; ny[ i ] = y[ i ]; }
      for( int k = 0; k < nFix; ++k ){ nx[ nReal + k ] = x[ fa[ k ] ]; ny[ nReal + k ] = y[ fa[ k ] ]; }
      delete [] x; delete [] y; x = nx; y = ny;
      Ncity = nReal + nFix;
      printf( "fixed edges: %d (dummy nodes %d..%d)\\n", nFix, nReal + 1, Ncity );
    }
  }''')

sub('evaluator.cpp', '''  else if( strcmp( type, "EUC_2D" ) == 0  ) {''',
'''  else if( strcmp( type, "GEOM" ) == 0  ) {     /* patch: World TSP metric, exactly as LKH / the record */
    for( int i = 0; i < Ncity; ++i )
      for( int j = 0; j < Ncity; ++j ){
        if( i >= nReal || j >= nReal ){ fEdgeDis[ i ][ j ] = ( i == j ) ? 0 : 10000000; continue; }
        double lati = M_PI * ( x[ i ] / 180.0 ), latj = M_PI * ( x[ j ] / 180.0 );
        double longi = M_PI * ( y[ i ] / 180.0 ), longj = M_PI * ( y[ j ] / 180.0 );
        double q1 = cos( latj ) * sin( longi - longj );
        double q3 = sin( ( longi - longj ) / 2.0 ), q4 = cos( ( longi - longj ) / 2.0 );
        double q2 = sin( lati + latj ) * q3 * q3 - sin( lati - latj ) * q4 * q4;
        double q5 = cos( lati - latj ) * q4 * q4 - cos( lati + latj ) * q3 * q3;
        fEdgeDis[ i ][ j ] = (int)( 6378388.0 * atan2( sqrt( q1 * q1 + q2 * q2 ), q5 ) + 1.0 );
      }
    for( int k = 0; k < nFix; ++k ){
      int m = nReal + k;
      fEdgeDis[ m ][ fa[ k ] ] = fEdgeDis[ fa[ k ] ][ m ] = 0;
      fEdgeDis[ m ][ fb[ k ] ] = fEdgeDis[ fb[ k ] ][ m ] = 0;
    }
  }
  else if( strcmp( type, "EUC_2D" ) == 0  ) {''')

sub('env.cpp', '''    if( fs == NULL || fEvaluator->ReadFrom( fs, tCurPop[ 0 ] ) == false ){ printf( "seed read error\\n" ); exit( 1 ); }
    fclose( fs );''',
'''    if( fs == NULL || fEvaluator->ReadFrom( fs, tCurPop[ 0 ] ) == false ){ printf( "seed read error\\n" ); exit( 1 ); }
    int k = 1;                               /* patch: further seed tours replace further random ones */
    while( k < fNumOfPop && fEvaluator->ReadFrom( fs, tCurPop[ k ] ) ) ++k;
    printf( "seeded %d tours\\n", k ); fflush( stdout );
    fclose( fs );''')

sub('env.cpp', '''    ++fCurNumOfGen;
  }''',
'''    ++fCurNumOfGen;
    if( fCkpt != NULL && fCurNumOfGen % 50 == 0 ){   /* patch: checkpoint the best tour (atomic rename) */
      char tmp[ 300 ], dst[ 300 ];
      sprintf( tmp, "%s.ckpt.tmp", fCkpt ); sprintf( dst, "%s.ckpt", fCkpt );
      FILE *fc = fopen( tmp, "w" );
      if( fc ){ fprintf( fc, "%d\\n", fCurNumOfGen ); fEvaluator->WriteTo( fc, tBest ); fclose( fc ); rename( tmp, dst ); }
    }
  }''')

sub('env.h', '''  char *fFileNameSeed;''', '''  char *fFileNameSeed;
  char *fCkpt;                             /* patch: checkpoint file prefix (NULL = none) */''')

sub('main.cpp', '''  gEnv->fFileNameSeed = NULL;''', '''  gEnv->fFileNameSeed = NULL;
  gEnv->fCkpt = dstFile;''')
print('patched')
