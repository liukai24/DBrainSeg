function varargout = kvlSmoothMesh( varargin )
%
%

numberOfOutputs = 0;
if nargout > numberOfOutputs
  error( 'Too many outputs requested' )
end

output = cell( 1, numberOfOutputs );
[ output{:} ] = kvlGEMSMatlab( 'SmoothMesh', varargin{:} );

for i = 1 : nargout
  varargout{ i } = output{ i };
end
